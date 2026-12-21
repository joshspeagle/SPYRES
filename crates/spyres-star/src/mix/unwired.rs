// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired MESA `26.4.1` mixing and turbulence parity routines ported verbatim:
//! - `update_rotation_mixing_info::check` and
//!   `update_rotation_mixing_info::check_D_omega`
//!   (`star/private/mix_info.f90:1743-1794`)
//! - `set_dPdr_dRhodr_info::slope_limit`
//!   (`star/private/mix_info.f90:2227-2240`)
//! - `switch_to_adiabatic` (`star/private/turb_info.f90:402-408`)

use spyres_utils::is_bad;

use crate::controls::StarError;
use crate::state::model::StarModel;

fn format_rotmix_diagnostics(model: &StarModel, k: usize) -> String {
    if !model.controls.rotation_flag {
        return String::new();
    }
    let mut parts: Vec<String> = Vec::new();
    let d_non_rot = model.aux.mixing.d_mix_non_rotation.get(k).copied();
    if let Some(v) = d_non_rot.filter(|&x| is_bad(x)) {
        parts.push(format!("D_mix_non_rotation({})={v:e}", k + 1));
    }
    let rm = &model.aux.rotmix;
    for (name, slice) in [
        ("D_visc", &rm.d_visc),
        ("D_DSI", &rm.d_dsi),
        ("D_SH", &rm.d_sh),
        ("D_SSI", &rm.d_ssi),
        ("D_ES", &rm.d_es),
        ("D_GSF", &rm.d_gsf),
        ("D_ST", &rm.d_st),
    ] {
        if let Some(&v) = slice.get(k) {
            if is_bad(v) {
                parts.push(format!("{name}({})={v:e}", k + 1));
            }
        }
    }
    if parts.is_empty() {
        String::new()
    } else {
        format!(" [{}]", parts.join(", "))
    }
}

/// Checks `s% D_mix(2:nz)` for `NaN`/`Inf` inside `update_rotation_mixing_info`
/// (`update_rotation_mixing_info::check` in `star/private/mix_info.f90:1743-1767`).
///
/// Upstream scans `k = 2..nz`, sets `ierr = -1` (and prints diagnostics under
/// `report_ierr`, stopping if `stop_for_bad_nums`) when `is_bad_num(s% D_mix(k))`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `d_mix.len() < nz` or
/// [`StarError::ConvergenceFailure`] if any `d_mix[k]` (`1..nz`) is non-finite.
pub fn check_d_mix_rot(
    model: &StarModel,
    label: &str,
) -> Result<(), StarError> {
    let nz = model.nz;
    if model.d_mix.len() < nz || model.mixing_type.len() < nz {
        return Err(StarError::InvalidInput(format!(
            "{label}: check arrays shorter than nz={nz} \
             (star/private/mix_info.f90:1743-1767)"
        )));
    }
    let mut bad_lines: Vec<String> = Vec::new();
    for k in 1..nz {
        if is_bad(model.d_mix[k]) {
            let extra = format_rotmix_diagnostics(model, k);
            bad_lines.push(format!(
                "{label} mixing_type={:?} D_mix={:e} at k={}{extra}",
                model.mixing_type[k],
                model.d_mix[k],
                k + 1,
            ));
        }
    }
    if bad_lines.is_empty() {
        Ok(())
    } else {
        Err(StarError::ConvergenceFailure(format!(
            "update_rotation_mixing_info::check failed \
             (star/private/mix_info.f90:1743-1767, ierr = -1): {}",
            bad_lines.join("; ")
        )))
    }
}

/// Checks `s% D_omega(2:nz)` for `NaN`/`Inf` inside
/// `update_rotation_mixing_info` (`update_rotation_mixing_info::check_D_omega`
/// in `star/private/mix_info.f90:1769-1794`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `d_omega.len() < nz` or
/// [`StarError::ConvergenceFailure`] if any `d_omega[k]` (`1..nz`) is
/// non-finite.
pub fn check_d_omega_rot(
    model: &StarModel,
    label: &str,
) -> Result<(), StarError> {
    let nz = model.nz;
    if model.aux.rotmix.d_omega.len() < nz || model.mixing_type.len() < nz {
        return Err(StarError::InvalidInput(format!(
            "{label}: check_D_omega arrays shorter than nz={nz} \
             (star/private/mix_info.f90:1769-1794)"
        )));
    }
    let mut bad_lines: Vec<String> = Vec::new();
    for k in 1..nz {
        let d_omega = model.aux.rotmix.d_omega[k];
        if is_bad(d_omega) {
            let extra = format_rotmix_diagnostics(model, k);
            bad_lines.push(format!(
                "{label} mixing_type={:?} D_omega={d_omega:e} \
                 doing_finish_load_model={} at k={}{extra}",
                model.mixing_type[k],
                model.aux.doing_finish_load_model,
                k + 1,
            ));
        }
    }
    if bad_lines.is_empty() {
        Ok(())
    } else {
        Err(StarError::ConvergenceFailure(format!(
            "update_rotation_mixing_info::check_D_omega failed \
             (star/private/mix_info.f90:1769-1794, ierr = -1): {}",
            bad_lines.join("; ")
        )))
    }
}

/// Minmod slope limiter `set_dPdr_dRhodr_info::slope_limit`
/// (`star/private/mix_info.f90:2227-2240`) at 0-based zone `k`
/// (`1 <= k && k + 1 < v.len()`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `k == 0 || k + 1 >= v.len()`.
pub fn slope_limit(
    v: &[f64],
    k: usize,
    dr_m1: f64,
    dr_00: f64,
) -> Result<f64, StarError> {
    if k == 0 || k + 1 >= v.len() {
        return Err(StarError::InvalidInput(format!(
            "slope_limit: index k={k} out of range 1..{} \
             (star/private/mix_info.f90:2227-2240; #169)",
            v.len().saturating_sub(1)
        )));
    }
    let s_00 = (v[k - 1] - v[k]) / dr_m1;
    let s_p1 = (v[k] - v[k + 1]) / dr_00;
    if s_00 * s_p1 < 0.0 {
        Ok(0.0)
    } else if s_00.abs() > s_p1.abs() {
        Ok(s_p1)
    } else {
        Ok(s_00)
    }
}

/// Switches face `k` (`0`-based) temperature gradient `gradT_ad(k)` and
/// `gradT(k)` to the adiabatic gradient `grada_face_ad(k)`
/// (`switch_to_adiabatic` in `star/private/turb_info.f90:402-408`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `k >= model.gradt_ad.len()`,
/// `k >= model.gradt.len()`, or `k >= model.aux.mixing.grada_face_ad.len()`.
pub fn switch_to_adiabatic(
    model: &mut StarModel,
    k: usize,
) -> Result<(), StarError> {
    let Some(&grada_face_ad) = model.aux.mixing.grada_face_ad.get(k) else {
        return Err(StarError::InvalidInput(format!(
            "switch_to_adiabatic: k={k} out of range for grada_face_ad \
             (star/private/turb_info.f90:402-408; #169)"
        )));
    };
    if k >= model.gradt_ad.len() || k >= model.gradt.len() {
        return Err(StarError::InvalidInput(format!(
            "switch_to_adiabatic: k={k} out of range for gradt arrays \
             (star/private/turb_info.f90:402-408; #169)"
        )));
    }
    model.gradt_ad[k] = grada_face_ad;
    model.gradt[k] = grada_face_ad.val;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::{StarControls, StarJobControls};
    use crate::state::star_ad::StarAdOrder1;
    use spyres_const::MixingType;

    #[test]
    fn smoke_check_d_mix_rot_and_check_d_omega_rot() {
        let mut model = StarModel::new(
            3,
            vec![1],
            StarJobControls::default(),
            StarControls::default(),
        );
        model.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.rotation_flag = true;
        }).unwrap();
        model.mixing_type = vec![MixingType::ConvectiveMixing; 3];
        model.d_mix = vec![1.0e10, 1.0e10, 1.0e10];
        model.aux.rotmix.d_omega = vec![0.0, 1.0e9, 2.0e9];

        assert!(check_d_mix_rot(&model, "ok").is_ok());
        assert!(check_d_omega_rot(&model, "ok").is_ok());

        model.d_mix[2] = f64::NAN;
        assert!(check_d_mix_rot(&model, "nan_dmix").is_err());

        model.aux.rotmix.d_omega[1] = f64::INFINITY;
        assert!(check_d_omega_rot(&model, "inf_domega").is_err());
    }

    #[test]
    fn smoke_slope_limit_and_switch_to_adiabatic() {
        let v = [10.0, 6.0, 5.0, 7.0];
        // Both slopes positive -> picks smaller magnitude s_p1 = (6 - 5)/1 = 1.0.
        assert_eq!(slope_limit(&v, 1, 1.0, 1.0).unwrap(), 1.0);
        // Extremum at k = 2 -> opposite signs -> 0.0.
        assert_eq!(slope_limit(&v, 2, 1.0, 1.0).unwrap(), 0.0);

        let mut model = StarModel::new(
            2,
            vec![1],
            StarJobControls::default(),
            StarControls::default(),
        );
        model.aux.mixing.grada_face_ad[1] = StarAdOrder1::constant(0.398);
        switch_to_adiabatic(&mut model, 1).unwrap();
        assert_eq!(model.gradt[1], 0.398);
        assert_eq!(model.gradt_ad[1].val, 0.398);
    }
}
