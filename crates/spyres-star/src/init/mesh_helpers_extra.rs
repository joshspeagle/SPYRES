// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired MESA `26.4.1` mesh/remesh helper routines across:
//! - `star/private/adjust_mass.f90` (`eval_total_angular_momentum`, `set_D_omega`)
//! - `star/private/adjust_mesh_split_merge.f90` (`total_KE`, `total_PE`, `total_IE`)
//! - `star/private/adjust_mesh_support.f90` (`set_boundary_values`)
//! - `star/private/mesh_adjust.f90` (`do_xh_pt_var`)
//! - `star/private/mesh_plan.f90` (`check_before_smooth`, `test_new`)

use spyres_autodiff::f_max_mesa;
use spyres_interp1d::interpolate_vector_pm;

use crate::controls::StarError;
use crate::state::model::StarModel;

// ===========================================================================
// star/private/adjust_mass.f90:555-577, 1574-1622
// ===========================================================================

/// Integrates cell-mass-averaged specific angular momentum `j_rot` from zone 1
/// to `nz_last` (`do_adjust_mass::eval_total_angular_momentum`,
/// `star/private/adjust_mass.f90:555-577`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `nz_last` exceeds `cell_mass.len()`
/// or `j_rot.len()` (`#169`).
pub fn eval_total_angular_momentum(
    rotation_flag: bool,
    nz: usize,
    cell_mass: &[f64],
    j_rot: &[f64],
    nz_last: usize,
) -> Result<f64, StarError> {
    if !rotation_flag {
        return Ok(0.0);
    }
    if nz_last > cell_mass.len() || nz_last > j_rot.len() {
        return Err(StarError::InvalidInput(format!(
            "eval_total_angular_momentum: nz_last ({nz_last}) exceeds array \
             length ({}/{}) (#169)",
            cell_mass.len(),
            j_rot.len()
        )));
    }
    let mut total_j = 0.0;
    let mut dm00 = 0.0;
    for k_1 in 1..=nz_last {
        let dmm1 = dm00;
        dm00 = cell_mass[k_1 - 1];
        let dm = if k_1 == nz {
            0.5 * dmm1 + dm00
        } else if k_1 == nz_last {
            0.5 * dmm1
        } else {
            0.5 * (dmm1 + dm00)
        };
        total_j += dm * j_rot[k_1 - 1];
    }
    Ok(total_j)
}

/// Interpolates rotational diffusion coefficient `D_omega` from `rxm_old` onto
/// `rxm_new` via piecewise-monotonic cubic interpolation (`interp_pm`) and
/// zeroes exterior layers `0..k_newval-1` (`set_D_omega`,
/// `star/private/adjust_mass.f90:1574-1622`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if slice lengths are shorter than `nz`
/// or `interpolate_vector_pm` fails.
pub fn set_d_omega(
    nz: usize,
    k_newval_1based: usize,
    rxm_old: &[f64],
    rxm_new: &[f64],
    d_omega: &mut [f64],
) -> Result<(), StarError> {
    if nz == 0 || rxm_old.len() < nz || rxm_new.len() < nz || d_omega.len() < nz
    {
        return Err(StarError::InvalidInput(format!(
            "set_D_omega: arrays shorter than nz={nz} (#169)"
        )));
    }
    let mut oldloc = Vec::with_capacity(nz);
    oldloc.push(0.0);
    oldloc.extend_from_slice(&rxm_old[1..nz]);
    let oldval = d_omega[..nz].to_vec();
    let newval = interpolate_vector_pm(&oldloc, &oldval, &rxm_new[..nz])
        .map_err(|e| {
            StarError::InvalidInput(format!("adjust_mass set_D_omega: {e}"))
        })?;
    let split = k_newval_1based.saturating_sub(1).min(nz);
    d_omega[..split].fill(0.0);
    d_omega[split..nz].copy_from_slice(&newval[split..nz]);
    Ok(())
}

// ===========================================================================
// star/private/adjust_mesh_split_merge.f90:1395-1441
// ===========================================================================

/// Computes total stellar kinetic energy in erg (`total_KE`,
/// `star/private/adjust_mesh_split_merge.f90:1395-1413`).
pub fn total_ke(model: &StarModel) -> f64 {
    let nz = model.nz;
    let mut ke = 0.0;
    if model.controls.u_flag {
        for k in 0..nz {
            let u = model.u[k];
            ke += 0.5 * model.dm[k] * (u * u);
        }
    } else if model.controls.v_flag && nz > 0 {
        for k in 0..(nz - 1) {
            let v0 = model.v[k];
            let v1 = model.v[k + 1];
            ke += 0.25 * model.dm[k] * (v0 * v0 + v1 * v1);
        }
        let k = nz - 1;
        let vk = model.v[k];
        let vc = model.v_center;
        ke += 0.25 * model.dm[k] * (vk * vk + vc * vc);
    }
    ke
}

/// Computes total stellar gravitational potential energy in erg (`total_PE`,
/// `star/private/adjust_mesh_split_merge.f90:1416-1429`).
pub fn total_pe(model: &StarModel) -> f64 {
    let mut pe = 0.0;
    let mut rr = model.r_center;
    for k in (0..model.nz).rev() {
        let rl = rr;
        rr = model.r[k];
        let rc = 0.5 * (rl + rr);
        let mc = model.m[k] - 0.5 * model.dm[k];
        pe -= model.cgrav[k] * mc * model.dm[k] / rc;
    }
    pe
}

/// Computes total stellar internal energy in erg (`total_IE`,
/// `star/private/adjust_mesh_split_merge.f90:1432-1441`).
pub fn total_ie(model: &StarModel) -> f64 {
    let mut ie = 0.0;
    for k in 0..model.nz {
        let specific_ie = model.energy[k];
        ie += specific_ie * model.dm[k];
    }
    ie
}

// ===========================================================================
// star/private/adjust_mesh_support.f90:400-410
// ===========================================================================

/// Averages cell-centered `src(1:nz)` onto outer cell faces `dest_col(1:nz)`
/// with `dest_col[0] = src[0]` (`set_boundary_values`,
/// `star/private/adjust_mesh_support.f90:400-410`).
pub fn set_boundary_values(nz: usize, src: &[f64], dest_col: &mut [f64]) {
    if nz == 0 || src.len() < nz || dest_col.len() < nz {
        return;
    }
    dest_col[0] = src[0];
    for k in 1..nz {
        dest_col[k] = (src[k - 1] + src[k]) / 2.0;
    }
}

// ===========================================================================
// star/private/mesh_adjust.f90:643-695
// ===========================================================================

/// Interpolates a single point-valued packed hydro variable `i_var` from
/// `xh_old` (plus `center_val` at `nz_old`) onto `xq_new` over 1-based zones
/// `nzlo_1based..=nzhi_1based`, clamping interpolated values at `0.0` and
/// copying unchanged outer/inner zones (`do_xh_pt_var`,
/// `star/private/mesh_adjust.f90:643-695`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if indices/array lengths are invalid or
/// `interpolate_vector_pm` fails.
pub fn do_xh_pt_var(
    i_var: usize,
    nz: usize,
    nz_old: usize,
    nzlo_1based: usize,
    nzhi_1based: usize,
    xh: &mut [f64],
    nvar_xh: usize,
    xh_old: &[f64],
    nvar_xh_old: usize,
    center_val: f64,
    xq_old_plus1: &[f64],
    xq_new: &[f64],
) -> Result<(), StarError> {
    if nzlo_1based == 0
        || nzhi_1based > nz
        || nzlo_1based > nzhi_1based
        || i_var >= nvar_xh
        || i_var >= nvar_xh_old
    {
        return Err(StarError::InvalidInput(format!(
            "do_xh_pt_var: invalid range [{nzlo_1based}, {nzhi_1based}] for \
             nz={nz} or var index i_var={i_var} (#169)"
        )));
    }
    let n = nzhi_1based - nzlo_1based + 1;
    if xh.len() < nz * nvar_xh
        || xh_old.len() < nz_old * nvar_xh_old
        || xq_old_plus1.len() < nz_old + 1
        || xq_new.len() < n
    {
        return Err(StarError::InvalidInput(String::from(
            "do_xh_pt_var: input buffer shorter than required grid size (#169)",
        )));
    }

    let mut var_old_plus1 = Vec::with_capacity(nz_old + 1);
    for k in 0..nz_old {
        var_old_plus1.push(xh_old[k * nvar_xh_old + i_var]);
    }
    var_old_plus1.push(center_val);

    let var_new = interpolate_vector_pm(
        &xq_old_plus1[..=nz_old],
        &var_old_plus1,
        &xq_new[..n],
    )
    .map_err(|e| {
        StarError::InvalidInput(format!("mesh_adjust do_xh_pt_var: {e}"))
    })?;

    for k_1 in nzlo_1based..=nzhi_1based {
        xh[(k_1 - 1) * nvar_xh + i_var] =
            f_max_mesa(0.0, var_new[k_1 - nzlo_1based]);
    }

    for k in 0..(nzlo_1based - 1) {
        xh[k * nvar_xh + i_var] = xh_old[k * nvar_xh_old + i_var];
    }

    if nzhi_1based < nz {
        let count = nz - nzhi_1based - 1;
        for k in 0..=count {
            xh[(nz - 1 - k) * nvar_xh + i_var] =
                xh_old[(nz_old - 1 - k) * nvar_xh_old + i_var];
        }
    }
    Ok(())
}

// ===========================================================================
// star/private/mesh_plan.f90:183-316
// ===========================================================================

/// Verifies monotonic `comes_from` and exterior-mass coordinate alignment
/// before smoothing (`do_mesh_plan::check_before_smooth`,
/// `star/private/mesh_plan.f90:183-263`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if any cell violates parent ordering or
/// coordinate containment in `[xqold_start, xqold_end)`.
pub fn check_before_smooth(
    nz_old: usize,
    nz_new: usize,
    comes_from_1based: &[usize],
    xq_old: &[f64],
    xq_new: &[f64],
) -> Result<(), StarError> {
    if nz_new == 0
        || nz_old == 0
        || comes_from_1based.len() < nz_new
        || xq_old.len() < nz_old
        || xq_new.len() < nz_new
    {
        return Err(StarError::InvalidInput(String::from(
            "mesh plan check_before_smooth: empty or short plan arrays",
        )));
    }
    if comes_from_1based[0] != 1 || xq_old[0] != xq_new[0] {
        return Err(StarError::InvalidInput(String::from(
            "mesh plan check_before_smooth: bad value from k=1 \
             (star/private/mesh_plan.f90:190-194)",
        )));
    }

    for k in 1..nz_new {
        let xq0 = xq_new[k];
        let k_old = comes_from_1based[k];
        if k_old == 0 || k_old > nz_old {
            return Err(StarError::InvalidInput(format!(
                "mesh plan check_before_smooth: k_old={k_old} out of bounds \
                 1..={nz_old} (#169)"
            )));
        }
        let xqold_start = xq_old[k_old - 1];
        let xqold_end = if k_old == nz_old { 1.0 } else { xq_old[k_old] };
        let prev_old = comes_from_1based[k - 1];
        match k_old.cmp(&prev_old) {
            std::cmp::Ordering::Greater => {
                if xq0 != xqold_start {
                    return Err(StarError::InvalidInput(format!(
                        "mesh plan check_before_smooth: xq0 ({xq0}) != \
                         xqold_start ({xqold_start}) at k={} \
                         (star/private/mesh_plan.f90:205-229)",
                        k + 1
                    )));
                }
            }
            std::cmp::Ordering::Equal => {
                if !(xq0 > xqold_start && xq0 < xqold_end) {
                    return Err(StarError::InvalidInput(format!(
                        "mesh plan check_before_smooth: xq0 ({xq0}) not in \
                         ({xqold_start}, {xqold_end}) at k={} \
                         (star/private/mesh_plan.f90:230-245)",
                        k + 1
                    )));
                }
            }
            std::cmp::Ordering::Less => {
                return Err(StarError::InvalidInput(format!(
                    "mesh plan check_before_smooth: comes_from({})={k_old} < \
                     comes_from({})={prev_old} \
                     (star/private/mesh_plan.f90:246-251)",
                    k + 1,
                    k
                )));
            }
        }
    }
    Ok(())
}

/// Validates positivity of `dq_new` and bounds of `comes_from` and `xq_new`
/// (`do_mesh_plan::test_new`, `star/private/mesh_plan.f90:266-316`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if any new cell has `dq_new <= 0`, an
/// out-of-range `comes_from`, or `xq_new` falls outside `[xq_old(k_old),
/// xq_old(k_old + 1)]`.
pub fn test_new(
    nz_old: usize,
    nz_new: usize,
    comes_from_1based: &[usize],
    xq_old: &[f64],
    xq_new: &[f64],
    dq_new: &[f64],
) -> Result<(), StarError> {
    if comes_from_1based.len() < nz_new
        || xq_old.len() < nz_old
        || xq_new.len() < nz_new
        || dq_new.len() < nz_new
    {
        return Err(StarError::InvalidInput(String::from(
            "test_new: mesh plan arrays shorter than nz_new/nz_old",
        )));
    }
    for k in 0..nz_new {
        if dq_new[k] <= 0.0 {
            return Err(StarError::InvalidInput(format!(
                "test_new: bad dq_new({})={} (star/private/mesh_plan.f90:272-291)",
                k + 1,
                dq_new[k]
            )));
        }
        let k_old = comes_from_1based[k];
        if k_old == 0 || k_old > nz_old {
            return Err(StarError::InvalidInput(format!(
                "test_new: bad value for comes_from({})={k_old} \
                 (star/private/mesh_plan.f90:293-298)",
                k + 1
            )));
        }
        if xq_new[k] < xq_old[k_old - 1] {
            return Err(StarError::InvalidInput(format!(
                "test_new: xq_new({}) < xq_old({k_old}) \
                 (star/private/mesh_plan.f90:299-305)",
                k + 1
            )));
        }
        if k_old < nz_old && xq_new[k] > xq_old[k_old] {
            return Err(StarError::InvalidInput(format!(
                "test_new: xq_new({}) > xq_old({}) \
                 (star/private/mesh_plan.f90:306-314)",
                k + 1,
                k_old + 1
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::{StarControls, StarJobControls};
    use crate::init::zams::load_zams_model;

    #[test]
    fn angular_momentum_d_omega_energies_and_boundary_values_smoke() {
        let model = load_zams_model(
            StarControls {
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("1 Msun ZAMS should load");
        assert_eq!(
            eval_total_angular_momentum(false, 4, &[1.0; 4], &[1.0; 4], 4)
                .unwrap(),
            0.0
        );
        let j = eval_total_angular_momentum(
            true,
            4,
            &[2.0, 2.0, 2.0, 2.0],
            &[1.0, 1.0, 1.0, 1.0],
            4,
        )
        .unwrap();
        assert!((j - 8.0).abs() < 1.0e-14);

        let rxm_old = [0.0, 0.25, 0.5, 1.0];
        let rxm_new = [0.0, 0.3, 0.6, 1.0];
        let mut d_om = [1.0, 2.0, 4.0, 8.0];
        set_d_omega(4, 2, &rxm_old, &rxm_new, &mut d_om).expect("set_d_omega");
        assert_eq!(d_om[0], 0.0);
        assert!(d_om[1] > 2.0 && d_om[1] < 4.0);

        let mut ke_model = model.clone();
        ke_model.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.v_flag = true;
        }).unwrap();
        ke_model.v = vec![1.0e5; ke_model.nz];
        assert!(total_ke(&ke_model) > 0.0);
        assert!(total_pe(&model) < 0.0);
        assert!(total_ie(&model) > 0.0);

        let mut faces = vec![0.0; 3];
        set_boundary_values(3, &[10.0, 20.0, 30.0], &mut faces);
        assert_eq!(faces, vec![10.0, 15.0, 25.0]);
    }

    #[test]
    fn mesh_adjust_xh_pt_var_and_mesh_plan_checks_smoke() {
        let xq_old_plus1 = [0.0, 0.5, 1.0];
        let xh_old = [1.0, 3.0];
        let xq_new = [0.25, 0.75];
        let mut xh = vec![0.0; 2];
        do_xh_pt_var(
            0,
            2,
            2,
            1,
            2,
            &mut xh,
            1,
            &xh_old,
            1,
            5.0,
            &xq_old_plus1,
            &xq_new,
        )
        .expect("do_xh_pt_var");
        assert!(xh[0] > 1.0 && xh[1] < 5.0);

        let xq_old = [0.0, 0.5];
        let cf = [1, 1, 2];
        let xq_n = [0.0, 0.25, 0.5];
        let dq_n = [0.25, 0.25, 0.5];
        check_before_smooth(2, 3, &cf, &xq_old, &xq_n)
            .expect("check_before_smooth");
        test_new(2, 3, &cf, &xq_old, &xq_n, &dq_n).expect("test_new");
        assert!(check_before_smooth(2, 3, &[2, 1, 2], &xq_old, &xq_n).is_err());
        assert!(test_new(2, 3, &cf, &xq_old, &xq_n, &[0.0, 0.25, 0.5]).is_err());
    }
}
