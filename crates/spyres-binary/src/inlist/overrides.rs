// SPDX-License-Identifier: GPL-3.0-or-later
//! Audited post-load override, extras-hook, and internal-write mutators for
//! [`BinaryInlistControls`] on [`BinarySystem`] (`#1815`).

use spyres_schema::provenance::{
    ControlWriteLog, OverrideError, ProvenanceValue, SourceLocation, WriteKind,
    WriteRecord,
};

use crate::inlist::controls::BinaryInlistControls;
use crate::system::system::BinarySystem;

fn require_no_subscript(
    namelist: &str,
    key: &str,
    subscript: Option<&str>,
) -> Result<(), OverrideError> {
    if let Some(sub) = subscript {
        return Err(OverrideError::InvalidSubscript {
            namelist: namelist.to_owned(),
            key: key.to_owned(),
            subscript: sub.to_owned(),
        });
    }
    Ok(())
}

fn expect_bool(
    namelist: &str,
    key: &str,
    val: &ProvenanceValue,
) -> Result<bool, OverrideError> {
    match val {
        ProvenanceValue::Bool(v) => Ok(*v),
        other => Err(OverrideError::TypeMismatch {
            namelist: namelist.to_owned(),
            key: key.to_owned(),
            expected: "bool",
            got: other.type_name(),
        }),
    }
}

fn expect_f64(
    namelist: &str,
    key: &str,
    val: &ProvenanceValue,
) -> Result<f64, OverrideError> {
    match val {
        ProvenanceValue::Float { value, .. } => Ok(*value),
        other => Err(OverrideError::TypeMismatch {
            namelist: namelist.to_owned(),
            key: key.to_owned(),
            expected: "float",
            got: other.type_name(),
        }),
    }
}

fn expect_i64(
    namelist: &str,
    key: &str,
    val: &ProvenanceValue,
) -> Result<i64, OverrideError> {
    match val {
        ProvenanceValue::Int(v) => Ok(*v),
        other => Err(OverrideError::TypeMismatch {
            namelist: namelist.to_owned(),
            key: key.to_owned(),
            expected: "int",
            got: other.type_name(),
        }),
    }
}

fn expect_usize(
    namelist: &str,
    key: &str,
    val: &ProvenanceValue,
) -> Result<usize, OverrideError> {
    let raw = expect_i64(namelist, key, val)?;
    usize::try_from(raw).map_err(|_| OverrideError::ValidationFailed {
        message: format!("control '{namelist}.{key}' requires non-negative int, got {raw}"),
    })
}

fn expect_string(
    namelist: &str,
    key: &str,
    val: &ProvenanceValue,
) -> Result<String, OverrideError> {
    match val {
        ProvenanceValue::String(s) => Ok(s.clone()),
        other => Err(OverrideError::TypeMismatch {
            namelist: namelist.to_owned(),
            key: key.to_owned(),
            expected: "string",
            got: other.type_name(),
        }),
    }
}

macro_rules! assign_scalar {
    (bool, $nl:expr, $key:expr, $field:expr, $val:expr) => {{
        let old = ProvenanceValue::Bool($field);
        $field = expect_bool($nl, $key, $val)?;
        Ok(old)
    }};
    (f64, $nl:expr, $key:expr, $field:expr, $val:expr) => {{
        let old = ProvenanceValue::float($field);
        $field = expect_f64($nl, $key, $val)?;
        Ok(old)
    }};
    (i64, $nl:expr, $key:expr, $field:expr, $val:expr) => {{
        let old = ProvenanceValue::Int($field);
        $field = expect_i64($nl, $key, $val)?;
        Ok(old)
    }};
    (usize, $nl:expr, $key:expr, $field:expr, $val:expr) => {{
        let prev = i64::try_from($field).unwrap_or(i64::MAX);
        let old = ProvenanceValue::Int(prev);
        $field = expect_usize($nl, $key, $val)?;
        Ok(old)
    }};
    (string, $nl:expr, $key:expr, $field:expr, $val:expr) => {{
        let old = ProvenanceValue::String($field.clone());
        $field = expect_string($nl, $key, $val)?;
        Ok(old)
    }};
}

fn apply_binary_job_field(
    ctrl: &mut BinaryInlistControls,
    key_l: &str,
    subscript: Option<&str>,
    value: &ProvenanceValue,
) -> Result<ProvenanceValue, OverrideError> {
    let nl = "binary_job";
    require_no_subscript(nl, key_l, subscript)?;
    match key_l {
        "evolve_both_stars" => {
            assign_scalar!(bool, nl, key_l, ctrl.evolve_both_stars, value)
        }
        "change_initial_ignore_rlof_flag" => assign_scalar!(
            bool,
            nl,
            key_l,
            ctrl.change_initial_ignore_rlof_flag,
            value
        ),
        "change_ignore_rlof_flag" => {
            assign_scalar!(bool, nl, key_l, ctrl.change_ignore_rlof_flag, value)
        }
        "new_ignore_rlof_flag" => {
            assign_scalar!(bool, nl, key_l, ctrl.new_ignore_rlof_flag, value)
        }
        "change_point_mass_i" => {
            assign_scalar!(bool, nl, key_l, ctrl.change_point_mass_i, value)
        }
        "new_point_mass_i" => {
            assign_scalar!(i64, nl, key_l, ctrl.new_point_mass_i, value)
        }
        "change_m2" => assign_scalar!(bool, nl, key_l, ctrl.change_m2, value),
        "new_m2" => assign_scalar!(f64, nl, key_l, ctrl.new_m2, value),
        "change_separation_eccentricity" => assign_scalar!(
            bool,
            nl,
            key_l,
            ctrl.change_separation_eccentricity,
            value
        ),
        "change_period_eccentricity" => assign_scalar!(
            bool,
            nl,
            key_l,
            ctrl.change_period_eccentricity,
            value
        ),
        "change_initial_period_eccentricity" => assign_scalar!(
            bool,
            nl,
            key_l,
            ctrl.change_initial_period_eccentricity,
            value
        ),
        "new_separation" => {
            assign_scalar!(f64, nl, key_l, ctrl.new_separation, value)
        }
        "new_period" => assign_scalar!(f64, nl, key_l, ctrl.new_period, value),
        "new_eccentricity" => {
            assign_scalar!(f64, nl, key_l, ctrl.new_eccentricity, value)
        }
        "change_model_twins_flag" => {
            assign_scalar!(bool, nl, key_l, ctrl.change_model_twins_flag, value)
        }
        "new_model_twins_flag" => {
            assign_scalar!(bool, nl, key_l, ctrl.new_model_twins_flag, value)
        }
        "history_interval" => {
            assign_scalar!(usize, nl, key_l, ctrl.history_interval, value)
        }
        "append_to_star_history" => {
            assign_scalar!(bool, nl, key_l, ctrl.append_to_star_history, value)
        }
        _ => Err(OverrideError::UnknownControl {
            namelist: String::from(nl),
            key: key_l.to_owned(),
        }),
    }
}

#[allow(clippy::too_many_lines)]
fn apply_binary_controls_field(
    ctrl: &mut BinaryInlistControls,
    key_l: &str,
    subscript: Option<&str>,
    value: &ProvenanceValue,
) -> Result<ProvenanceValue, OverrideError> {
    let nl = "binary_controls";
    require_no_subscript(nl, key_l, subscript)?;
    match key_l {
        "m1" | "m1_msun" => assign_scalar!(f64, nl, key_l, ctrl.m1_msun, value),
        "m2" | "m2_msun" => assign_scalar!(f64, nl, key_l, ctrl.m2_msun, value),
        "initial_period_in_days" => {
            assign_scalar!(f64, nl, key_l, ctrl.initial_period_in_days, value)
        }
        "initial_separation_in_rsuns" => assign_scalar!(
            f64,
            nl,
            key_l,
            ctrl.initial_separation_in_rsuns,
            value
        ),
        "initial_eccentricity" => {
            assign_scalar!(f64, nl, key_l, ctrl.initial_eccentricity, value)
        }
        "min_eccentricity" => {
            assign_scalar!(f64, nl, key_l, ctrl.min_eccentricity, value)
        }
        "max_eccentricity" => {
            assign_scalar!(f64, nl, key_l, ctrl.max_eccentricity, value)
        }
        "initial_bh_spin" => {
            assign_scalar!(f64, nl, key_l, ctrl.initial_bh_spin, value)
        }
        "keep_donor_fixed" => {
            assign_scalar!(bool, nl, key_l, ctrl.keep_donor_fixed, value)
        }
        "mdot_limit_donor_switch" => {
            assign_scalar!(f64, nl, key_l, ctrl.mdot_limit_donor_switch, value)
        }
        "mdot_scheme" => {
            assign_scalar!(string, nl, key_l, ctrl.mdot_scheme, value)
        }
        "max_tries_to_achieve" => {
            assign_scalar!(i64, nl, key_l, ctrl.max_tries_to_achieve, value)
        }
        "solver_type" => {
            assign_scalar!(string, nl, key_l, ctrl.solver_type, value)
        }
        "cur_mdot_frac" => {
            assign_scalar!(f64, nl, key_l, ctrl.cur_mdot_frac, value)
        }
        "max_explicit_abs_mdot" => {
            assign_scalar!(f64, nl, key_l, ctrl.max_explicit_abs_mdot, value)
        }
        "max_implicit_abs_mdot" => {
            assign_scalar!(f64, nl, key_l, ctrl.max_implicit_abs_mdot, value)
        }
        "accretor_overflow_terminate" => assign_scalar!(
            f64,
            nl,
            key_l,
            ctrl.accretor_overflow_terminate,
            value
        ),
        "terminate_if_initial_overflow" => assign_scalar!(
            bool,
            nl,
            key_l,
            ctrl.terminate_if_initial_overflow,
            value
        ),
        "terminate_if_l2_overflow" => {
            assign_scalar!(bool, nl, key_l, ctrl.terminate_if_l2_overflow, value)
        }
        "mass_transfer_alpha" => {
            assign_scalar!(f64, nl, key_l, ctrl.mass_transfer_alpha, value)
        }
        "mass_transfer_beta" => {
            assign_scalar!(f64, nl, key_l, ctrl.mass_transfer_beta, value)
        }
        "mass_transfer_delta" => {
            assign_scalar!(f64, nl, key_l, ctrl.mass_transfer_delta, value)
        }
        "mass_transfer_gamma" => {
            assign_scalar!(f64, nl, key_l, ctrl.mass_transfer_gamma, value)
        }
        "limit_retention_by_mdot_edd" => assign_scalar!(
            bool,
            nl,
            key_l,
            ctrl.limit_retention_by_mdot_edd,
            value
        ),
        "use_radiation_corrected_transfer_rate" => assign_scalar!(
            bool,
            nl,
            key_l,
            ctrl.use_radiation_corrected_transfer_rate,
            value
        ),
        "do_j_accretion" => {
            assign_scalar!(bool, nl, key_l, ctrl.do_j_accretion, value)
        }
        "do_wind_mass_transfer_1" => {
            assign_scalar!(bool, nl, key_l, ctrl.do_wind_mass_transfer_1, value)
        }
        "do_wind_mass_transfer_2" => {
            assign_scalar!(bool, nl, key_l, ctrl.do_wind_mass_transfer_2, value)
        }
        "wind_bh_alpha_2" => {
            assign_scalar!(f64, nl, key_l, ctrl.wind_bh_alpha_2, value)
        }
        "max_wind_transfer_fraction_2" => assign_scalar!(
            f64,
            nl,
            key_l,
            ctrl.max_wind_transfer_fraction_2,
            value
        ),
        "do_jdot_gr" => {
            assign_scalar!(bool, nl, key_l, ctrl.do_jdot_gr, value)
        }
        "do_jdot_ml" => {
            assign_scalar!(bool, nl, key_l, ctrl.do_jdot_ml, value)
        }
        "do_jdot_ls" => {
            assign_scalar!(bool, nl, key_l, ctrl.do_jdot_ls, value)
        }
        "do_jdot_missing_wind" => {
            assign_scalar!(bool, nl, key_l, ctrl.do_jdot_missing_wind, value)
        }
        "do_jdot_mb" => {
            assign_scalar!(bool, nl, key_l, ctrl.do_jdot_mb, value)
        }
        "jdot_multiplier" => {
            assign_scalar!(f64, nl, key_l, ctrl.jdot_multiplier, value)
        }
        "do_tidal_circ" => {
            assign_scalar!(bool, nl, key_l, ctrl.do_tidal_circ, value)
        }
        "do_tidal_sync" => {
            assign_scalar!(bool, nl, key_l, ctrl.do_tidal_sync, value)
        }
        "circ_type_1" => {
            assign_scalar!(string, nl, key_l, ctrl.circ_type_1, value)
        }
        "circ_type_2" => {
            assign_scalar!(string, nl, key_l, ctrl.circ_type_2, value)
        }
        "sync_type_1" => {
            assign_scalar!(string, nl, key_l, ctrl.sync_type_1, value)
        }
        "sync_type_2" => {
            assign_scalar!(string, nl, key_l, ctrl.sync_type_2, value)
        }
        "sync_mode_1" => {
            assign_scalar!(string, nl, key_l, ctrl.sync_mode_1, value)
        }
        "ftid_1" => assign_scalar!(f64, nl, key_l, ctrl.ftid_1, value),
        "tidal_reduction" => {
            assign_scalar!(f64, nl, key_l, ctrl.tidal_reduction, value)
        }
        "use_tidal_deformation" => {
            assign_scalar!(bool, nl, key_l, ctrl.use_tidal_deformation, value)
        }
        "f_sync_switch_from_rot_defor" => assign_scalar!(
            f64,
            nl,
            key_l,
            ctrl.f_sync_switch_from_rot_defor,
            value
        ),
        "f_sync_switch_lim" => {
            assign_scalar!(f64, nl, key_l, ctrl.f_sync_switch_lim, value)
        }
        "f_sync_switch_width" => {
            assign_scalar!(f64, nl, key_l, ctrl.f_sync_switch_width, value)
        }
        "use_eccentricity_enhancement" => assign_scalar!(
            bool,
            nl,
            key_l,
            ctrl.use_eccentricity_enhancement,
            value
        ),
        "max_abs_edot_enhance" => {
            assign_scalar!(f64, nl, key_l, ctrl.max_abs_edot_enhance, value)
        }
        "anomaly_steps" => {
            assign_scalar!(usize, nl, key_l, ctrl.anomaly_steps, value)
        }
        "accretion_powered_irradiation" => assign_scalar!(
            bool,
            nl,
            key_l,
            ctrl.accretion_powered_irradiation,
            value
        ),
        "use_accretor_luminosity_for_irrad" => assign_scalar!(
            bool,
            nl,
            key_l,
            ctrl.use_accretor_luminosity_for_irrad,
            value
        ),
        "col_depth_for_eps_extra" => {
            assign_scalar!(f64, nl, key_l, ctrl.col_depth_for_eps_extra, value)
        }
        "irrad_flux_at_std_distance" => assign_scalar!(
            f64,
            nl,
            key_l,
            ctrl.irrad_flux_at_std_distance,
            value
        ),
        "std_distance_for_irradiation" => assign_scalar!(
            f64,
            nl,
            key_l,
            ctrl.std_distance_for_irradiation,
            value
        ),
        "max_f_irr" => assign_scalar!(f64, nl, key_l, ctrl.max_f_irr, value),
        "ce_begin_at_max_implicit_abs_mdot" => assign_scalar!(
            bool,
            nl,
            key_l,
            ctrl.ce_begin_at_max_implicit_abs_mdot,
            value
        ),
        "dt_reduction_factor_for_j" => assign_scalar!(
            f64,
            nl,
            key_l,
            ctrl.dt_reduction_factor_for_j,
            value
        ),
        "fr_hard" => assign_scalar!(f64, nl, key_l, ctrl.fr_hard, value),
        "fj" => assign_scalar!(f64, nl, key_l, ctrl.fj, value),
        "fj_hard" => assign_scalar!(f64, nl, key_l, ctrl.fj_hard, value),
        "use_other_rlo_mdot" => {
            assign_scalar!(bool, nl, key_l, ctrl.use_other_rlo_mdot, value)
        }
        "use_other_implicit_function_to_solve" => assign_scalar!(
            bool,
            nl,
            key_l,
            ctrl.use_other_implicit_function_to_solve,
            value
        ),
        "use_other_adjust_mdots" => {
            assign_scalar!(bool, nl, key_l, ctrl.use_other_adjust_mdots, value)
        }
        "use_other_binary_wind_transfer" => assign_scalar!(
            bool,
            nl,
            key_l,
            ctrl.use_other_binary_wind_transfer,
            value
        ),
        "use_other_jdot_gr" => {
            assign_scalar!(bool, nl, key_l, ctrl.use_other_jdot_gr, value)
        }
        "use_other_jdot_ml" => {
            assign_scalar!(bool, nl, key_l, ctrl.use_other_jdot_ml, value)
        }
        "use_other_jdot_ls" => {
            assign_scalar!(bool, nl, key_l, ctrl.use_other_jdot_ls, value)
        }
        "use_other_jdot_missing_wind" => assign_scalar!(
            bool,
            nl,
            key_l,
            ctrl.use_other_jdot_missing_wind,
            value
        ),
        "use_other_jdot_mb" => {
            assign_scalar!(bool, nl, key_l, ctrl.use_other_jdot_mb, value)
        }
        "use_other_extra_jdot" => {
            assign_scalar!(bool, nl, key_l, ctrl.use_other_extra_jdot, value)
        }
        "use_other_edot_tidal" => {
            assign_scalar!(bool, nl, key_l, ctrl.use_other_edot_tidal, value)
        }
        "use_other_edot_enhance" => {
            assign_scalar!(bool, nl, key_l, ctrl.use_other_edot_enhance, value)
        }
        "use_other_extra_edot" => {
            assign_scalar!(bool, nl, key_l, ctrl.use_other_extra_edot, value)
        }
        "use_other_sync_spin_to_orbit" => assign_scalar!(
            bool,
            nl,
            key_l,
            ctrl.use_other_sync_spin_to_orbit,
            value
        ),
        "use_other_tsync" => {
            assign_scalar!(bool, nl, key_l, ctrl.use_other_tsync, value)
        }
        "use_other_tidal_deformation_switch_function" => assign_scalar!(
            bool,
            nl,
            key_l,
            ctrl.use_other_tidal_deformation_switch_function,
            value
        ),
        "use_other_ce_binary_evolve_step" => assign_scalar!(
            bool,
            nl,
            key_l,
            ctrl.use_other_ce_binary_evolve_step,
            value
        ),
        "use_other_ce_binary_finish_step" => assign_scalar!(
            bool,
            nl,
            key_l,
            ctrl.use_other_ce_binary_finish_step,
            value
        ),
        _ => Err(OverrideError::UnknownControl {
            namelist: String::from(nl),
            key: key_l.to_owned(),
        }),
    }
}

fn dispatch_binary_field(
    ctrl: &mut BinaryInlistControls,
    namelist_l: &str,
    key_l: &str,
    subscript: Option<&str>,
    value: &ProvenanceValue,
) -> Result<ProvenanceValue, OverrideError> {
    match namelist_l {
        "binary_job" => apply_binary_job_field(ctrl, key_l, subscript, value),
        "binary_controls" => {
            apply_binary_controls_field(ctrl, key_l, subscript, value)
        }
        _ => Err(OverrideError::UnknownControl {
            namelist: namelist_l.to_owned(),
            key: key_l.to_owned(),
        }),
    }
}

impl BinarySystem {
    /// Returns the append-only runtime write log attached to `self.controls`.
    #[must_use]
    pub const fn control_write_log(&self) -> &ControlWriteLog {
        self.controls.write_log()
    }

    /// Applies an audited `CFG-RTW-002` explicit override to
    /// `&binary_controls` or `&binary_job`, failing closed before mutating
    /// state if metadata, key, subscript, or value type is invalid.
    ///
    /// # Errors
    /// Returns [`OverrideError`] on blank `actor`/`reason`, unknown namelist
    /// or key, unsupported subscript, or type mismatch.
    pub fn override_control(
        &mut self,
        namelist: &str,
        key: &str,
        subscript: Option<&str>,
        value: &ProvenanceValue,
        actor: &str,
        reason: &str,
    ) -> Result<(), OverrideError> {
        let nl_l = namelist.trim().to_ascii_lowercase();
        let key_l = key.trim().to_ascii_lowercase();
        let mn = i64::try_from(self.model_number).ok();
        let old_val = {
            ControlWriteLog::validate_override_metadata(actor, reason)?;
            let mut probe = self.controls.get().clone();
            dispatch_binary_field(&mut probe, &nl_l, &key_l, subscript, value)?
        };
        let src = SourceLocation::new(actor, None, &nl_l);
        self.controls.apply_override(
            WriteRecord {
                kind: WriteKind::ExplicitOverride,
                namelist: &nl_l,
                key: &key_l,
                subscript,
                old_value: Some(old_val),
                value: value.clone(),
                model_number: mn,
                source: src,
                reason: Some(reason),
                actor: Some(actor),
                site_id: None,
            },
            |ctrl| {
                dispatch_binary_field(ctrl, &nl_l, &key_l, subscript, value)
                    .map(|_| ())
            },
        )
    }

    /// Applies an audited `CFG-RTW-002` `ExtrasHook` update to
    /// `&binary_controls` or `&binary_job`.
    ///
    /// # Errors
    /// Returns [`OverrideError`] on unknown namelist/key, bad subscript, or
    /// type mismatch before mutating state.
    pub fn apply_extras_control_write(
        &mut self,
        namelist: &str,
        key: &str,
        value: &ProvenanceValue,
        actor: &str,
    ) -> Result<(), OverrideError> {
        let nl_l = namelist.trim().to_ascii_lowercase();
        let key_l = key.trim().to_ascii_lowercase();
        let mn = i64::try_from(self.model_number).ok();
        let old_val = {
            let mut probe = self.controls.get().clone();
            dispatch_binary_field(&mut probe, &nl_l, &key_l, None, value)?
        };
        let src = SourceLocation::new(actor, None, &nl_l);
        self.controls.apply_extras_write(
            WriteRecord {
                kind: WriteKind::ExtrasHook,
                namelist: &nl_l,
                key: &key_l,
                subscript: None,
                old_value: Some(old_val),
                value: value.clone(),
                model_number: mn,
                source: src,
                reason: None,
                actor: Some(actor),
                site_id: None,
            },
            |ctrl| {
                let _ = dispatch_binary_field(ctrl, &nl_l, &key_l, None, value);
            },
        );
        Ok(())
    }

    /// Records a bit-exact `f64` internal write to `BinaryInlistControls`
    /// whenever `old.to_bits() != new.to_bits()`.
    pub(crate) fn sync_internal_binary_control_f64(
        &mut self,
        site_id: &str,
        mesa_ref: &str,
        key: &str,
        new_val: f64,
        get: impl Fn(&BinaryInlistControls) -> f64,
        set: impl FnOnce(&mut BinaryInlistControls, f64),
    ) {
        let old_val = get(self.controls.get());
        if old_val.to_bits() == new_val.to_bits() {
            return;
        }
        let mn = i64::try_from(self.model_number).ok();
        self.controls.apply_internal_write(
            WriteRecord {
                kind: WriteKind::MesaInternalWrite,
                namelist: "binary_controls",
                key,
                subscript: None,
                old_value: Some(ProvenanceValue::float(old_val)),
                value: ProvenanceValue::float(new_val),
                model_number: mn,
                source: SourceLocation::new(mesa_ref, None, "binary_controls"),
                reason: None,
                actor: None,
                site_id: Some(site_id),
            },
            |ctrl| set(ctrl, new_val),
        );
    }

    /// Records an `i64` internal write to `BinaryInlistControls` when changed.
    pub(crate) fn sync_internal_binary_control_i64(
        &mut self,
        site_id: &str,
        mesa_ref: &str,
        key: &str,
        new_val: i64,
        get: impl Fn(&BinaryInlistControls) -> i64,
        set: impl FnOnce(&mut BinaryInlistControls, i64),
    ) {
        let old_val = get(self.controls.get());
        if old_val == new_val {
            return;
        }
        let mn = i64::try_from(self.model_number).ok();
        self.controls.apply_internal_write(
            WriteRecord {
                kind: WriteKind::MesaInternalWrite,
                namelist: "binary_controls",
                key,
                subscript: None,
                old_value: Some(ProvenanceValue::Int(old_val)),
                value: ProvenanceValue::Int(new_val),
                model_number: mn,
                source: SourceLocation::new(mesa_ref, None, "binary_controls"),
                reason: None,
                actor: None,
                site_id: Some(site_id),
            },
            |ctrl| set(ctrl, new_val),
        );
    }

    /// Records a `bool` internal write to `BinaryInlistControls` when changed.
    pub(crate) fn sync_internal_binary_control_bool(
        &mut self,
        site_id: &str,
        mesa_ref: &str,
        key: &str,
        new_val: bool,
        get: impl Fn(&BinaryInlistControls) -> bool,
        set: impl FnOnce(&mut BinaryInlistControls, bool),
    ) {
        let old_val = get(self.controls.get());
        if old_val == new_val {
            return;
        }
        let mn = i64::try_from(self.model_number).ok();
        self.controls.apply_internal_write(
            WriteRecord {
                kind: WriteKind::MesaInternalWrite,
                namelist: "binary_controls",
                key,
                subscript: None,
                old_value: Some(ProvenanceValue::Bool(old_val)),
                value: ProvenanceValue::Bool(new_val),
                model_number: mn,
                source: SourceLocation::new(mesa_ref, None, "binary_controls"),
                reason: None,
                actor: None,
                site_id: Some(site_id),
            },
            |ctrl| set(ctrl, new_val),
        );
    }

    /// Records a `String` internal write to `BinaryInlistControls` when changed.
    pub(crate) fn sync_internal_binary_control_string(
        &mut self,
        site_id: &str,
        mesa_ref: &str,
        key: &str,
        new_val: String,
        get: impl Fn(&BinaryInlistControls) -> &str,
        set: impl FnOnce(&mut BinaryInlistControls, String),
    ) {
        let old_val = get(self.controls.get()).to_owned();
        if old_val == new_val {
            return;
        }
        let mn = i64::try_from(self.model_number).ok();
        self.controls.apply_internal_write(
            WriteRecord {
                kind: WriteKind::MesaInternalWrite,
                namelist: "binary_controls",
                key,
                subscript: None,
                old_value: Some(ProvenanceValue::String(old_val)),
                value: ProvenanceValue::String(new_val.clone()),
                model_number: mn,
                source: SourceLocation::new(mesa_ref, None, "binary_controls"),
                reason: None,
                actor: None,
                site_id: Some(site_id),
            },
            |ctrl| set(ctrl, new_val),
        );
    }
}

#[cfg(test)]
mod tests {
    use spyres_schema::provenance::{OverrideError, ProvenanceValue, WriteKind};
    use spyres_star::io::report::set_phot_info;
    use spyres_star::{load_zams_model, StarControls, StarJobControls};

    use super::*;
    use crate::inlist::controls::BinaryInlistControls;
    use crate::inlist::namelist_io::binary_set_control_namelist;

    fn sample_pm_binary() -> BinarySystem {
        let mut donor = load_zams_model(
            StarControls {
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("load zams donor");
        set_phot_info(&mut donor);
        BinarySystem::new_point_mass(donor, 1.4, 5.0, 0.0, false, 0.0)
    }

    fn sample_two_star_binary() -> BinarySystem {
        let mut s1 = load_zams_model(
            StarControls {
                initial_mass: 1.0,
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("load star 1");
        let mut s2 = s1.clone();
        set_phot_info(&mut s1);
        set_phot_info(&mut s2);
        let bctrl = BinaryInlistControls {
            evolve_both_stars: true,
            m1_msun: 1.0,
            m2_msun: 1.0,
            initial_period_in_days: 5.0,
            terminate_if_initial_overflow: false,
            ..BinaryInlistControls::default()
        };
        BinarySystem::from_controls_two_stars(s1, s2, bctrl)
            .expect("construct two-star binary")
    }

    #[test]
    fn override_control_fails_closed_before_mutating() {
        let mut sys = sample_pm_binary();
        let initial_mdot = sys.controls.max_implicit_abs_mdot.to_bits();
        let initial_hist = sys.controls.history_interval;

        assert_eq!(
            sys.override_control(
                "binary_controls",
                "max_implicit_abs_mdot",
                None,
                &ProvenanceValue::float(2.0),
                "   ",
                "valid reason",
            ),
            Err(OverrideError::EmptyActor)
        );
        assert_eq!(
            sys.override_control(
                "binary_controls",
                "max_implicit_abs_mdot",
                None,
                &ProvenanceValue::float(2.0),
                "test:actor",
                "\t ",
            ),
            Err(OverrideError::EmptyReason)
        );
        assert!(matches!(
            sys.override_control(
                "unknown_namelist",
                "max_implicit_abs_mdot",
                None,
                &ProvenanceValue::float(2.0),
                "test:actor",
                "reason",
            ),
            Err(OverrideError::UnknownControl { .. })
        ));
        assert!(matches!(
            sys.override_control(
                "binary_controls",
                "no_such_key",
                None,
                &ProvenanceValue::Bool(true),
                "test:actor",
                "reason",
            ),
            Err(OverrideError::UnknownControl { .. })
        ));
        assert!(matches!(
            sys.override_control(
                "binary_controls",
                "max_implicit_abs_mdot",
                Some("1"),
                &ProvenanceValue::float(2.0),
                "test:actor",
                "reason",
            ),
            Err(OverrideError::InvalidSubscript { .. })
        ));
        assert!(matches!(
            sys.override_control(
                "binary_controls",
                "max_implicit_abs_mdot",
                None,
                &ProvenanceValue::Bool(true),
                "test:actor",
                "reason",
            ),
            Err(OverrideError::TypeMismatch { .. })
        ));
        assert!(matches!(
            sys.override_control(
                "binary_job",
                "history_interval",
                None,
                &ProvenanceValue::Int(-1),
                "test:actor",
                "reason",
            ),
            Err(OverrideError::ValidationFailed { .. })
        ));
        assert!(binary_set_control_namelist(&mut sys, "no_such_key", "1").is_err());

        assert_eq!(sys.controls.max_implicit_abs_mdot.to_bits(), initial_mdot);
        assert_eq!(sys.controls.history_interval, initial_hist);
        assert_eq!(sys.control_write_log().events().len(), 1);
        assert_eq!(
            sys.control_write_log().events()[0].key,
            "__freeze_initial__"
        );
    }

    #[test]
    fn overrides_extras_and_internal_bit_transitions_record_provenance() {
        let mut sys = sample_pm_binary();
        let neg_zero = -0.0_f64;
        let pos_zero = 0.0_f64;
        let nan_a = f64::from_bits(0x7ff8_0000_0000_0001);
        let nan_b = f64::from_bits(0x7ff8_0000_0000_0002);

        sys.override_control(
            "binary_controls",
            "max_implicit_abs_mdot",
            None,
            &ProvenanceValue::float(neg_zero),
            "test:override",
            "seed negative zero",
        )
        .expect("override ok");
        sys.apply_extras_control_write(
            "binary_controls",
            "terminate_if_l2_overflow",
            &ProvenanceValue::Bool(true),
            "extras:test_hook",
        )
        .expect("extras write ok");

        // Identical bit pattern is skipped.
        sys.sync_internal_binary_control_f64(
            "test:sync:zero",
            "binary/private/binary_evolve.f90:1",
            "max_implicit_abs_mdot",
            neg_zero,
            |c| c.max_implicit_abs_mdot,
            |c, v| c.max_implicit_abs_mdot = v,
        );
        // Sign bit change `-0.0 -> +0.0` is recorded.
        sys.sync_internal_binary_control_f64(
            "test:sync:zero",
            "binary/private/binary_evolve.f90:1",
            "max_implicit_abs_mdot",
            pos_zero,
            |c| c.max_implicit_abs_mdot,
            |c, v| c.max_implicit_abs_mdot = v,
        );
        // Distinct NaN payloads are recorded and deduplicated under one note.
        sys.sync_internal_binary_control_f64(
            "test:sync:zero",
            "binary/private/binary_evolve.f90:1",
            "max_implicit_abs_mdot",
            nan_a,
            |c| c.max_implicit_abs_mdot,
            |c, v| c.max_implicit_abs_mdot = v,
        );
        sys.sync_internal_binary_control_f64(
            "test:sync:zero",
            "binary/private/binary_evolve.f90:1",
            "max_implicit_abs_mdot",
            nan_b,
            |c| c.max_implicit_abs_mdot,
            |c, v| c.max_implicit_abs_mdot = v,
        );

        let events = sys.control_write_log().events();
        assert_eq!(events.len(), 6);
        assert_eq!(events[0].kind, WriteKind::StageDefault);
        assert_eq!(events[1].kind, WriteKind::ExplicitOverride);
        assert_eq!(events[1].actor.as_deref(), Some("test:override"));
        assert_eq!(events[1].reason.as_deref(), Some("seed negative zero"));
        assert_eq!(events[2].kind, WriteKind::ExtrasHook);
        assert_eq!(events[2].actor.as_deref(), Some("extras:test_hook"));
        assert_eq!(events[3].kind, WriteKind::MesaInternalWrite);
        assert_eq!(
            events[3].old_value,
            Some(ProvenanceValue::float(neg_zero))
        );
        assert_eq!(events[3].value, ProvenanceValue::float(pos_zero));
        assert_eq!(events[4].value, ProvenanceValue::float(nan_a));
        assert_eq!(events[5].value, ProvenanceValue::float(nan_b));
        assert_eq!(sys.controls.max_implicit_abs_mdot.to_bits(), nan_b.to_bits());

        let notes = sys.control_write_log().internal_write_notes();
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0].site_id, "test:sync:zero");
        assert_eq!(notes[0].count, 3);
        assert_eq!(notes[0].last_new_value, ProvenanceValue::float(nan_b));

        binary_set_control_namelist(&mut sys, "do_jdot_gr", ".false.")
            .expect("namelist setter ok");
        let last = sys.control_write_log().events().last().expect("event");
        assert_eq!(last.kind, WriteKind::ExplicitOverride);
        assert_eq!(last.key, "do_jdot_gr");
    }

    #[test]
    fn post_freeze_initial_bh_spin_clamp_records_upstream_site_ids() {
        let mut sys_low = sample_two_star_binary();
        sys_low
            .override_control(
                "binary_controls",
                "initial_bh_spin",
                None,
                &ProvenanceValue::float(-0.25),
                "test:bh_spin",
                "set negative spin prior to collapse",
            )
            .expect("override low spin");
        sys_low.set_point_mass_i(2).expect("collapse low spin");
        assert_eq!(sys_low.controls.initial_bh_spin.to_bits(), 0.0_f64.to_bits());
        let last_low = sys_low
            .control_write_log()
            .events()
            .last()
            .expect("clamp event");
        assert_eq!(last_low.kind, WriteKind::MesaInternalWrite);
        assert_eq!(
            last_low.site_id.as_deref(),
            Some("binary_evolve:initial_bh_spin:l145")
        );

        let mut sys_high = sample_two_star_binary();
        sys_high
            .override_control(
                "binary_controls",
                "initial_bh_spin",
                None,
                &ProvenanceValue::float(1.5),
                "test:bh_spin",
                "set super-extremal spin prior to collapse",
            )
            .expect("override high spin");
        sys_high.set_point_mass_i(2).expect("collapse high spin");
        assert_eq!(
            sys_high.controls.initial_bh_spin.to_bits(),
            1.0_f64.to_bits()
        );
        let last_high = sys_high
            .control_write_log()
            .events()
            .last()
            .expect("clamp event");
        assert_eq!(last_high.kind, WriteKind::MesaInternalWrite);
        assert_eq!(
            last_high.site_id.as_deref(),
            Some("binary_evolve:initial_bh_spin:l148")
        );
    }
}
