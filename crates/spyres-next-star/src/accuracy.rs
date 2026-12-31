// SPDX-License-Identifier: GPL-3.0-or-later
//! Accuracy dial scaling for [`StarConfig`] and its active timestep, spatial,
//! solver, burning, and diffusion controls.
//!
//! General scaling rule:
//! A limit on error per step scales with `f`; a guard or a user's hard limit
//! scales with `min(1, f)`; a physical threshold never.
//!
//! One exception: hard counterparts of change limits that already scale with
//! `f` through `mesa.time_delta_coeff` (for example `delta_lgl_nuc_hard_limit`,
//! `delta_lgrho_cntr_hard_limit`, `dx_nuc_drop_hard_limit`, and the other
//! `*_hard_limit` companions in `mesa_limits.rs`) scale with `f` through that
//! same multiplier rather than `min(1, f)`, avoiding `hard < soft` retry loops
//! when loosening (`f > 1`).
//!
//! At `(One, One, One)`, [`apply_accuracy_dial`] returns `Ok(None)` without
//! touching any field or bit.
//!
//! Scope notes:
//! - Relaxations before the run are not scaled (they build the start, not the
//!   star).
//! - Split-merge AMR (`use_split_merge_amr` /
//!   `split_merge_amr_mesh_delta_coeff` and `split_merge_amr_dq_min`) does not
//!   follow the layers' factor — for a star in that mode the knob scales steps
//!   and not layers (intake refuses non-default
//!   `split_merge_amr_mesh_delta_coeff`).

use std::fmt::Write as _;

use spyres_next_engine::dial::Accuracy;
use spyres_next_engine::error::ConfigError;

use crate::recipe::{CorrectorPass, StarConfig};

/// Independent accuracy multipliers for the three numerical axes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AccuracyFactors {
    /// Time-step and temporal error multiplier (`f = steps.factor()`).
    pub steps: Accuracy,
    /// Spatial layer multiplier (`g = layers.factor().sqrt()`).
    pub layers: Accuracy,
    /// Solver, burn-row, and split-burn tolerance multiplier (`s = solver.factor()`).
    pub solver: Accuracy,
}

impl AccuracyFactors {
    /// Constructs uniform factors with first-ladder default
    /// `solver = min(One, acc)`.
    #[must_use]
    pub const fn uniform(acc: Accuracy) -> Self {
        let solver = match acc {
            Accuracy::Half => Accuracy::Half,
            Accuracy::One
            | Accuracy::Two
            | Accuracy::Four
            | Accuracy::Eight => Accuracy::One,
        };
        Self {
            steps: acc,
            layers: acc,
            solver,
        }
    }

    /// Returns `true` when all three factors are [`Accuracy::One`].
    #[must_use]
    pub const fn is_identity(self) -> bool {
        matches!(
            (self.steps, self.layers, self.solver),
            (Accuracy::One, Accuracy::One, Accuracy::One)
        )
    }
}

/// One control scaled by [`apply_accuracy_dial`].
#[derive(Debug, Clone, PartialEq)]
pub struct AccuracyEntry {
    /// Control name in `<group>.<name>` form.
    pub name: &'static str,
    /// Original value before scaling.
    pub old: f64,
    /// Scaled value written back into the configuration.
    pub new: f64,
    /// Effective multiplier applied (`f`, `g`, `s`, `f.min(1.0)`, etc.).
    pub factor: f64,
    /// Optional rule name when a cap or exponent formula modified `new`.
    pub note: Option<&'static str>,
}

/// Record of every control modified by [`apply_accuracy_dial`].
#[derive(Debug, Clone, PartialEq)]
pub struct AccuracyReport {
    /// User-supplied primary accuracy label (e.g. `steps`).
    pub primary: Accuracy,
    /// Active three-axis multipliers.
    pub factors: AccuracyFactors,
    /// Scaled controls in deterministic application order.
    pub entries: Vec<AccuracyEntry>,
}

impl AccuracyReport {
    /// Formats the `accuracy_dial:` header and all `accuracy_scale:` lines
    /// for `run.txt`.
    #[must_use]
    pub fn format_lines(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "accuracy_dial: A={} steps={} layers={} solver={}",
            self.primary.factor(),
            self.factors.steps.factor(),
            self.factors.layers.factor(),
            self.factors.solver.factor(),
        );
        for e in &self.entries {
            if let Some(note) = e.note {
                let _ = writeln!(
                    out,
                    "accuracy_scale: {} {:e} -> {:e} (factor={:e}, capped_by={note})",
                    e.name, e.old, e.new, e.factor
                );
            } else {
                let _ = writeln!(
                    out,
                    "accuracy_scale: {} {:e} -> {:e} (factor={:e})",
                    e.name, e.old, e.new, e.factor
                );
            }
        }
        out
    }
}

/// Monotone tolerance scaling across `A = 0.5, 1, 2, 4, 8`.
///
/// For `s <= 1.0`, tightens linearly (`old * s`). For `s > 1.0`, relaxes up to
/// `old.max(cap)` so loosening never pushes a tolerance below its original
/// `A = 1` value.
#[must_use]
pub fn scale_monotone(old: f64, s: f64, cap: f64) -> f64 {
    if s <= 1.0 {
        old * s
    } else {
        (old * s).min(old.max(cap))
    }
}

fn require_finite_pos(name: &'static str, v: f64) -> Result<(), ConfigError> {
    if !(v.is_finite() && v > 0.0) {
        return Err(ConfigError::InvalidSetting {
            name,
            value: format!("{v:e}: must be finite and > 0 for accuracy dial"),
        });
    }
    Ok(())
}

fn active_limit(v: f64) -> bool {
    v.is_finite() && v > 0.0 && v < 1.0e90
}

fn push_scaled(
    entries: &mut Vec<AccuracyEntry>,
    name: &'static str,
    slot: &mut f64,
    factor: f64,
    note: Option<&'static str>,
) -> Result<(), ConfigError> {
    let old = *slot;
    require_finite_pos(name, old)?;
    let new = old * factor;
    if !new.is_finite() || new <= 0.0 {
        return Err(ConfigError::InvalidSetting {
            name,
            value: format!("{old:e} * {factor:e} = {new:e}"),
        });
    }
    if new.to_bits() != old.to_bits() {
        *slot = new;
        entries.push(AccuracyEntry {
            name,
            old,
            new,
            factor,
            note,
        });
    }
    Ok(())
}

fn push_pow(
    entries: &mut Vec<AccuracyEntry>,
    name: &'static str,
    slot: &mut f64,
    exp: f64,
) -> Result<(), ConfigError> {
    let old = *slot;
    if !old.is_finite() || old <= 1.0 {
        return Ok(());
    }
    let new = spyres_math::pow(old, exp);
    if !new.is_finite() || new <= 1.0 {
        return Err(ConfigError::InvalidSetting {
            name,
            value: format!("{old:e} ^ {exp:e} = {new:e}"),
        });
    }
    if new.to_bits() != old.to_bits() {
        *slot = new;
        entries.push(AccuracyEntry {
            name,
            old,
            new,
            factor: exp,
            note: Some("pow"),
        });
    }
    Ok(())
}

fn push_monotone(
    entries: &mut Vec<AccuracyEntry>,
    name: &'static str,
    slot: &mut f64,
    s: f64,
    cap: f64,
    cap_name: &'static str,
) -> Result<(), ConfigError> {
    let old = *slot;
    require_finite_pos(name, old)?;
    let raw = old * s;
    let new = scale_monotone(old, s, cap);
    if !new.is_finite() || new <= 0.0 {
        return Err(ConfigError::InvalidSetting {
            name,
            value: format!("scale_monotone({old:e}, {s:e}, {cap:e}) = {new:e}"),
        });
    }
    let note = (s > 1.0 && new.to_bits() != raw.to_bits()).then_some(cap_name);
    if new.to_bits() != old.to_bits() {
        *slot = new;
        entries.push(AccuracyEntry {
            name,
            old,
            new,
            factor: s,
            note,
        });
    }
    Ok(())
}

/// Applies `cfg.accuracy` once to `cfg` and its embedded `mesa_controls`,
/// recording `primary` as the header `A=` label (the value asked via
/// `STAR_ACCURACY`, which may differ from `cfg.accuracy.steps` when axes are
/// overridden individually).
///
/// A limit on error per step scales with `f`; a guard or a user's hard limit
/// scales with `min(1, f)`; a physical threshold never. Hard counterparts of
/// change limits already multiplied by `time_delta_coeff` are the one
/// exception (they move with `f` through `time_delta_coeff` to avoid
/// `hard < soft` retry loops).
///
/// Individual `mesa_limits` change limits multiplied by `time_delta_coeff` are
/// NOT scaled separately so nothing is double-scaled.
///
/// Returns `Ok(None)` without modifying any field when all three factors are
/// [`Accuracy::One`].
///
/// # Errors
///
/// Returns [`ConfigError::InvalidSetting`] when `force_timestep > 0.0` at any
/// non-identity accuracy setting, or when a scaled active control is
/// non-finite or non-positive.
#[allow(clippy::too_many_lines)]
pub fn apply_accuracy_dial_with_primary(
    cfg: &mut StarConfig,
    primary: Accuracy,
) -> Result<Option<AccuracyReport>, ConfigError> {
    let factors = cfg.accuracy;
    if factors.is_identity() {
        return Ok(None);
    }
    if cfg.mesa_controls.force_timestep > 0.0 {
        return Err(ConfigError::InvalidSetting {
            name: "force_timestep",
            value: format!(
                "{:e}: cannot apply accuracy dial ({}, {}, {}) with force_timestep > 0",
                cfg.mesa_controls.force_timestep,
                factors.steps.factor(),
                factors.layers.factor(),
                factors.solver.factor(),
            ),
        });
    }

    let f = factors.steps.factor();
    let f_guard = f.min(1.0);
    let g = factors.layers.factor().sqrt();
    let s = factors.solver.factor();
    let mut entries = Vec::new();

    // (a) Temporal controls (3-control rule: do NOT double-scale limits
    // already multiplied by time_delta_coeff).
    push_scaled(
        &mut entries,
        "mesa.time_delta_coeff",
        &mut cfg.mesa_controls.time_delta_coeff,
        f,
        None,
    )?;
    push_scaled(
        &mut entries,
        "star.varcontrol_target",
        &mut cfg.varcontrol_target,
        f,
        None,
    )?;
    push_scaled(
        &mut entries,
        "mesa.varcontrol_target",
        &mut cfg.mesa_controls.varcontrol_target,
        f,
        None,
    )?;
    if f < 1.0 && active_limit(cfg.mesa_controls.min_allowed_varcontrol_target)
    {
        push_scaled(
            &mut entries,
            "mesa.min_allowed_varcontrol_target",
            &mut cfg.mesa_controls.min_allowed_varcontrol_target,
            f,
            Some("tighten_only"),
        )?;
    }
    push_pow(
        &mut entries,
        "mesa.max_timestep_factor",
        &mut cfg.mesa_controls.max_timestep_factor,
        f,
    )?;
    push_pow(
        &mut entries,
        "mesa.max_timestep_factor_at_high_t",
        &mut cfg.mesa_controls.max_timestep_factor_at_high_t,
        f,
    )?;
    if f_guard < 1.0 {
        if active_limit(cfg.mesa_controls.max_timestep) {
            push_scaled(
                &mut entries,
                "mesa.max_timestep",
                &mut cfg.mesa_controls.max_timestep,
                f_guard,
                Some("guard_min_1_f"),
            )?;
        }
        if active_limit(cfg.mesa_controls.max_years_for_timestep) {
            push_scaled(
                &mut entries,
                "mesa.max_years_for_timestep",
                &mut cfg.mesa_controls.max_years_for_timestep,
                f_guard,
                Some("guard_min_1_f"),
            )?;
        }
        if active_limit(cfg.max_dt_yr) {
            push_scaled(
                &mut entries,
                "star.max_dt_yr",
                &mut cfg.max_dt_yr,
                f_guard,
                Some("guard_min_1_f"),
            )?;
        }
        if active_limit(cfg.mesa_controls.dt_div_min_dr_div_cs_limit) {
            push_scaled(
                &mut entries,
                "mesa.dt_div_min_dr_div_cs_limit",
                &mut cfg.mesa_controls.dt_div_min_dr_div_cs_limit,
                f_guard,
                Some("guard_min_1_f"),
            )?;
        }
        if active_limit(cfg.mesa_controls.dt_div_dt_cell_collapse_limit) {
            push_scaled(
                &mut entries,
                "mesa.dt_div_dt_cell_collapse_limit",
                &mut cfg.mesa_controls.dt_div_dt_cell_collapse_limit,
                f_guard,
                Some("guard_min_1_f"),
            )?;
        }
    }
    push_pow(&mut entries, "star.max_growth", &mut cfg.max_growth, f)?;

    if let Some(cap) = cfg.dynamical_cap.as_mut() {
        push_scaled(
            &mut entries,
            "dynamical_cap.factor",
            &mut cap.factor,
            f,
            None,
        )?;
    }
    push_scaled(
        &mut entries,
        "star.burn_target",
        &mut cfg.burn_target,
        f,
        None,
    )?;
    push_scaled(
        &mut entries,
        "star.split_target",
        &mut cfg.split_target,
        f,
        None,
    )?;
    if let Some(diff) = cfg.diffusion.as_mut() {
        push_scaled(
            &mut entries,
            "diffusion.step_tol",
            &mut diff.step.tol,
            f,
            None,
        )?;
    }
    if let CorrectorPass::Response(r) = &mut cfg.corrector {
        if r.reject_est_above.is_finite() {
            push_scaled(
                &mut entries,
                "response.reject_est_above",
                &mut r.reject_est_above,
                f,
                None,
            )?;
        }
        if f_guard < 1.0 && r.reject_clip_above.is_finite() {
            push_scaled(
                &mut entries,
                "response.reject_clip_above",
                &mut r.reject_clip_above,
                f_guard,
                Some("guard_min_1_f"),
            )?;
        }
        if r.regrow_factor > 1.0 {
            push_pow(
                &mut entries,
                "response.regrow_factor",
                &mut r.regrow_factor,
                f,
            )?;
        }
    }

    // (b) Spatial controls (scale mesh_delta_coeff only; keep smooth_delta_scale
    // and smooth_target_ratio_cap fixed, and do not double-scale mesh_max_dq
    // because remesh.rs multiplies max_dq * delta_coeff).
    push_scaled(
        &mut entries,
        "star.mesh_delta_coeff",
        &mut cfg.mesh_delta_coeff,
        g,
        Some("sqrt_layers"),
    )?;
    if let Some(ref mut h) = cfg.mesh_high_t {
        push_scaled(
            &mut entries,
            "star.mesh_high_t.coeff",
            &mut h.coeff,
            g,
            Some("sqrt_layers"),
        )?;
    }
    if g < 1.0 {
        push_scaled(
            &mut entries,
            "star.mesh_min_dq",
            &mut cfg.mesh_min_dq,
            g,
            Some("tighten_only"),
        )?;
        push_scaled(
            &mut entries,
            "star.mesh_min_dq_for_xa",
            &mut cfg.mesh_min_dq_for_xa,
            g,
            Some("tighten_only"),
        )?;
        push_scaled(
            &mut entries,
            "star.mesh_mesa_min_dq_for_xa",
            &mut cfg.mesh_mesa_min_dq_for_xa,
            g,
            Some("tighten_only"),
        )?;
    }

    // (c) Solver, burn-row, and split-burn controls (monotone formula).
    let step_ref = cfg.varcontrol_target;
    let solver_cap = 0.1 * step_ref;
    push_monotone(
        &mut entries,
        "star.newton_target",
        &mut cfg.newton_target,
        s,
        solver_cap,
        "0.1*varcontrol_target",
    )?;
    push_monotone(
        &mut entries,
        "star.compose_stop",
        &mut cfg.compose_stop,
        s,
        solver_cap,
        "0.1*varcontrol_target",
    )?;
    push_monotone(
        &mut entries,
        "star.cache_target",
        &mut cfg.cache_target,
        s,
        solver_cap,
        "0.1*varcontrol_target",
    )?;
    if let CorrectorPass::Response(r) = &mut cfg.corrector {
        push_monotone(
            &mut entries,
            "response.compose_stop",
            &mut r.compose_stop,
            s,
            solver_cap,
            "0.1*varcontrol_target",
        )?;
    }
    push_monotone(
        &mut entries,
        "star.burn_row_cell_tol",
        &mut cfg.burn_row_cell_tol,
        s,
        0.1,
        "0.1",
    )?;
    push_monotone(
        &mut entries,
        "star.burn_row_l1_tol",
        &mut cfg.burn_row_l1_tol,
        s,
        0.1,
        "0.1",
    )?;
    if let Some(op) = cfg.op_split.as_mut() {
        let active_drop = if active_limit(cfg.mesa_controls.dx_nuc_drop_limit) {
            cfg.mesa_controls.dx_nuc_drop_limit
                * cfg.mesa_controls.time_delta_coeff
        } else {
            f64::INFINITY
        };
        let split_cap = 0.1 * step_ref.min(active_drop);
        push_monotone(
            &mut entries,
            "op_split.burn_eps",
            &mut op.burn.eps,
            s,
            split_cap,
            "0.1*min(varcontrol,dx_nuc_drop)",
        )?;
        if op.burn.odescal > 0.0 {
            push_monotone(
                &mut entries,
                "op_split.burn_odescal",
                &mut op.burn.odescal,
                s,
                f64::INFINITY,
                "unbounded",
            )?;
        }
    }

    Ok(Some(AccuracyReport {
        primary,
        factors,
        entries,
    }))
}

/// Applies `cfg.accuracy` once to `cfg` using `cfg.accuracy.steps` as the
/// header `A=` label.
///
/// # Errors
///
/// Propagates errors from [`apply_accuracy_dial_with_primary`].
pub fn apply_accuracy_dial(
    cfg: &mut StarConfig,
) -> Result<Option<AccuracyReport>, ConfigError> {
    apply_accuracy_dial_with_primary(cfg, cfg.accuracy.steps)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesa_limits::DynamicalCap;
    use crate::opsplit::OpSplitSettings;
    use crate::response::ResponseCorrector;
    use spyres_next_net::split_burn::{NeuLoss, SplitBurnControls};

    fn sample_cfg() -> StarConfig {
        let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
        cfg.dynamical_cap = Some(DynamicalCap::default());
        cfg.corrector = CorrectorPass::Response(ResponseCorrector::default());
        cfg.mesa_controls.max_timestep_factor = 1.05;
        cfg.mesa_controls.max_timestep = 1.0e12;
        cfg.mesa_controls.max_years_for_timestep = 1.0e6;
        cfg.mesa_controls.dt_div_min_dr_div_cs_limit = 5.0;
        cfg.mesa_controls.dt_div_dt_cell_collapse_limit = 10.0;
        cfg.mesa_controls.delta_lgt_max_limit = 1.0e-3;
        cfg.mesa_controls.delta_lgrho_cntr_limit = 0.03;
        cfg.mesa_controls.dx_nuc_drop_limit = 8.0e-3;
        cfg.op_split = Some(OpSplitSettings {
            min_t: 1.0e9,
            burn: SplitBurnControls {
                eps: 1.0e-5,
                odescal: 1.0e-5,
                max_steps: 250,
            },
            neu: NeuLoss::Integrated {
                norm_fraction: None,
            },
            mesa_fallback: true,
        });
        cfg
    }

    #[test]
    fn identity_accuracy_returns_none_and_keeps_all_bits() {
        let mut cfg = sample_cfg();
        let before = format!("{cfg:?}");
        let rep = apply_accuracy_dial(&mut cfg).expect("identity ok");
        assert!(rep.is_none());
        assert_eq!(format!("{cfg:?}"), before);
    }

    #[test]
    fn force_timestep_positive_is_refused_away_from_one() {
        let mut cfg = sample_cfg();
        cfg.mesa_controls.force_timestep = 1.0e4;
        cfg.accuracy = AccuracyFactors::uniform(Accuracy::Two);
        let err = apply_accuracy_dial(&mut cfg)
            .expect_err("force_timestep must fail")
            .to_string();
        assert!(err.contains("force_timestep"), "{err}");
    }

    #[test]
    fn temporal_spatial_and_guard_rules_do_not_double_scale() {
        let base = sample_cfg();
        let mut tight = base.clone();
        tight.accuracy = AccuracyFactors {
            steps: Accuracy::Half,
            layers: Accuracy::Half,
            solver: Accuracy::Half,
        };
        let rep = apply_accuracy_dial(&mut tight)
            .expect("tight ok")
            .expect("report present");
        let text = rep.format_lines();
        assert!(text.contains("accuracy_dial: A=0.5"));
        assert!(text.contains("accuracy_scale: mesa.time_delta_coeff"));

        // 3-control rule: individual time_delta_coeff-multiplied limits stay raw.
        assert_eq!(
            tight.mesa_controls.time_delta_coeff.to_bits(),
            (base.mesa_controls.time_delta_coeff * 0.5).to_bits()
        );
        assert_eq!(
            tight.mesa_controls.delta_lgt_max_limit.to_bits(),
            base.mesa_controls.delta_lgt_max_limit.to_bits()
        );
        assert_eq!(
            tight.mesa_controls.delta_lgrho_cntr_limit.to_bits(),
            base.mesa_controls.delta_lgrho_cntr_limit.to_bits()
        );
        assert_eq!(
            tight.mesa_controls.dx_nuc_drop_limit.to_bits(),
            base.mesa_controls.dx_nuc_drop_limit.to_bits()
        );
        assert_eq!(
            tight.mesa_controls.min_allowed_varcontrol_target.to_bits(),
            (base.mesa_controls.min_allowed_varcontrol_target * 0.5).to_bits()
        );
        assert!(
            (tight.mesa_controls.max_timestep_factor
                - spyres_math::pow(1.05, 0.5))
            .abs()
                <= 1.0e-15
        );
        assert_eq!(
            tight.dynamical_cap.unwrap().factor.to_bits(),
            (base.dynamical_cap.unwrap().factor * 0.5).to_bits()
        );
        assert_eq!(
            tight.dynamical_cap.unwrap().gamma_threshold.to_bits(),
            base.dynamical_cap.unwrap().gamma_threshold.to_bits()
        );
        assert_eq!(
            tight.mesa_controls.max_timestep.to_bits(),
            (base.mesa_controls.max_timestep * 0.5).to_bits()
        );
        assert_eq!(
            tight.mesa_controls.dt_div_min_dr_div_cs_limit.to_bits(),
            (base.mesa_controls.dt_div_min_dr_div_cs_limit * 0.5).to_bits()
        );
        assert_eq!(
            tight.mesa_controls.dt_div_dt_cell_collapse_limit.to_bits(),
            (base.mesa_controls.dt_div_dt_cell_collapse_limit * 0.5).to_bits()
        );
        if let (CorrectorPass::Response(r), CorrectorPass::Response(b)) =
            (&tight.corrector, &base.corrector)
        {
            assert_eq!(
                r.reject_est_above.to_bits(),
                (b.reject_est_above * 0.5).to_bits()
            );
            assert_eq!(
                r.reject_clip_above.to_bits(),
                (b.reject_clip_above * 0.5).to_bits()
            );
            assert!(
                (r.regrow_factor - spyres_math::pow(b.regrow_factor, 0.5))
                    .abs()
                    <= 1.0e-15
            );
        } else {
            panic!("expected response corrector");
        }
        // Spatial: mesh_delta_coeff scaled by sqrt(0.5); smooth_delta_scale &
        // mesh_max_dq untouched.
        assert!(
            (tight.mesh_delta_coeff - base.mesh_delta_coeff * 0.5_f64.sqrt())
                .abs()
                <= 1.0e-15
        );
        assert_eq!(
            tight.mesh_smooth_delta_scale.to_bits(),
            base.mesh_smooth_delta_scale.to_bits()
        );
        assert_eq!(tight.mesh_max_dq.to_bits(), base.mesh_max_dq.to_bits());

        // Guards do not loosen when f > 1.
        let mut coarse = base.clone();
        coarse.accuracy = AccuracyFactors::uniform(Accuracy::Four);
        let _ = apply_accuracy_dial(&mut coarse).expect("coarse ok");
        assert_eq!(
            coarse.mesa_controls.max_timestep.to_bits(),
            base.mesa_controls.max_timestep.to_bits()
        );
        assert_eq!(
            coarse.mesa_controls.max_years_for_timestep.to_bits(),
            base.mesa_controls.max_years_for_timestep.to_bits()
        );
        assert_eq!(
            coarse.mesa_controls.dt_div_min_dr_div_cs_limit.to_bits(),
            base.mesa_controls.dt_div_min_dr_div_cs_limit.to_bits()
        );
        if let (CorrectorPass::Response(r), CorrectorPass::Response(b)) =
            (&coarse.corrector, &base.corrector)
        {
            assert_eq!(
                r.reject_clip_above.to_bits(),
                b.reject_clip_above.to_bits()
            );
            assert_eq!(
                r.reject_est_above.to_bits(),
                (b.reject_est_above * 4.0).to_bits()
            );
        }
    }

    #[test]
    fn solver_tolerances_are_monotone_non_decreasing_across_all_rungs() {
        let rungs = [
            Accuracy::Half,
            Accuracy::One,
            Accuracy::Two,
            Accuracy::Four,
            Accuracy::Eight,
        ];
        let mut rows = Vec::new();
        for a in rungs {
            let mut cfg = sample_cfg();
            cfg.accuracy = AccuracyFactors {
                steps: a,
                layers: a,
                solver: a,
            };
            let _ = apply_accuracy_dial(&mut cfg).expect("dial ok");
            let r_stop = match cfg.corrector {
                CorrectorPass::Response(r) => r.compose_stop,
                _ => panic!("expected response corrector"),
            };
            let op = cfg.op_split.expect("op_split");
            rows.push([
                cfg.newton_target,
                cfg.compose_stop,
                cfg.cache_target,
                r_stop,
                cfg.burn_row_cell_tol,
                cfg.burn_row_l1_tol,
                op.burn.eps,
                op.burn.odescal,
            ]);
        }
        for w in rows.windows(2) {
            for i in 0..w[0].len() {
                assert!(
                    w[1][i] >= w[0][i],
                    "tolerance {i} decreased: {:e} -> {:e}",
                    w[0][i],
                    w[1][i]
                );
            }
        }
    }

    #[test]
    fn mesh_high_t_coeff_scales_with_sqrt_layers_and_stays_exact_at_one() {
        use crate::remesh::{HighTCoeff, MeshControls};

        let mut base = sample_cfg();
        base.mesh_high_t = Some(HighTCoeff {
            coeff: 3.0,
            log_t_max_standard: 9.0,
            log_t_min_high: 9.5,
        });

        let eval_coeff = |cfg: &StarConfig, log_t: f64| {
            let mc = MeshControls {
                delta_coeff: cfg.mesh_delta_coeff,
                high_t: cfg.mesh_high_t,
                ..MeshControls::default()
            };
            mc.gval_delta_coeff(log_t * crate::consts::LN10)
        };

        let mut id = base.clone();
        id.accuracy = AccuracyFactors::default();
        assert!(apply_accuracy_dial(&mut id).expect("id ok").is_none());
        assert_eq!(id.mesh_high_t, base.mesh_high_t);

        for (layers, g) in
            [(Accuracy::Four, 2.0_f64), (Accuracy::Half, 0.5_f64.sqrt())]
        {
            let mut cfg = base.clone();
            cfg.accuracy = AccuracyFactors {
                steps: Accuracy::One,
                layers,
                solver: Accuracy::One,
            };
            let rep = apply_accuracy_dial(&mut cfg)
                .expect("dial ok")
                .expect("report");
            assert!(rep
                .entries
                .iter()
                .any(|e| e.name == "star.mesh_high_t.coeff"));
            for log_t in [8.9_f64, 9.2, 9.6] {
                let got = eval_coeff(&cfg, log_t);
                let want = eval_coeff(&base, log_t) * g;
                assert!(
                    (got - want).abs() <= 1.0e-14 * want.abs().max(1.0),
                    "layers={layers:?} log_t={log_t}: got={got:e} want={want:e}"
                );
            }
        }
    }
}
