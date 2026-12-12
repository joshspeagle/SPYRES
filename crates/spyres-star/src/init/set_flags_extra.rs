// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired MESA `26.4.1` structure-variable flag mutation helpers
//! (`star/private/set_flags.f90`).
//!
//! Covers the 16 previously unmapped `set_flags` routines:
//! - `set_RTI_flag::{del, insert}` (`star/private/set_flags.f90:267-286`)
//! - `set_TDC_to_RSP2_mesh` (`star/private/set_flags.f90:291-322`)
//! - `set_RSP2_flag::{insert1, remove1, del, insert}`
//!   (`star/private/set_flags.f90:426-471`)
//! - `set_RSP_flag::{insert1, remove1, del, insert}`
//!   (`star/private/set_flags.f90:529-573`)
//! - `set_w_div_wc_flag::{del, insert}` (`star/private/set_flags.f90:624-643`)
//! - `set_j_rot_flag` and `set_j_rot_flag::{del, insert}`
//!   (`star/private/set_flags.f90:648-715`)

use crate::controls::StarError;
use crate::hydro::vars::set_vars;
use crate::state::model::StarModel;

/// Unwired packed `xh`/`xh_start`/`xh_old` buffer descriptor carrying the
/// `nvar_hydro` stride and `generations` count needed by the `set_flags`
/// column insert/delete routines until `xh_old` and the remaining `VarLayout`
/// slots (`i_j_rot`, `i_Et_RSP`, `i_erad_RSP`, `i_Fr_RSP`) are wired in PR-b.
///
/// Upstream stores Fortran arrays `xs(nvar_hydro, nz)` column-major in Fortran,
/// which corresponds to row-major `[k * nvar_stride + var_idx]` with `k in
/// 0..nz` and `var_idx in 0..nvar_hydro`.
#[derive(Debug, Clone, Default)]
pub struct HydroFlagBuffers {
    /// Number of radial zones `s% nz`.
    pub nz: usize,
    /// Number of hydro variables before toggle (`nvar_hydro_old`).
    pub nvar_hydro_old: usize,
    /// Number of hydro variables after `set_var_info` / `update_nvar_allocs`.
    pub nvar_hydro: usize,
    /// Number of generations `s% generations`.
    pub generations: i32,
    /// Current hydro variable buffer `s% xh`.
    pub xh: Vec<f64>,
    /// Start-of-step hydro variable buffer `s% xh_start`.
    pub xh_start: Vec<f64>,
    /// Previous-step hydro variable buffer `s% xh_old`, if allocated.
    pub xh_old: Option<Vec<f64>>,
    /// Number of allocated columns (`size(xh_old, dim=2)`) for `xh_old`.
    pub xh_old_cols: usize,
    /// Number of hydro slots allocated in `xh` / `xh_start`.
    pub xh_cols: usize,
    /// Luminosity profile `s% L(1:nz)` used when restoring `i_lum` in
    /// `set_RSP_flag`.
    pub lum: Vec<f64>,
    /// Unwired `s% j_rot_flag` state (`star/private/set_flags.f90:662-665`).
    pub j_rot_flag: bool,
    /// 0-based `s% i_alpha_RTI` slot index.
    pub i_alpha_rti: usize,
    /// 0-based `s% i_w_div_wc` slot index.
    pub i_w_div_wc: usize,
    /// 0-based `s% i_j_rot` slot index.
    pub i_j_rot: usize,
}

/// Callback hooks corresponding to `set_var_info`, `update_nvar_allocs`,
/// `check_sizes`, and `set_chem_names` invoked inside `set_j_rot_flag`
/// (`star/private/set_flags.f90:674-690`).
pub trait JRotFlagHooks {
    /// Recomputes variable layout indices (`set_var_info`).
    fn set_var_info(
        &mut self,
        bufs: &mut HydroFlagBuffers,
    ) -> Result<(), StarError>;
    /// Reallocates hydro arrays from `nvar_hydro_old` to `bufs.nvar_hydro`
    /// (`update_nvar_allocs`).
    fn update_nvar_allocs(
        &mut self,
        bufs: &mut HydroFlagBuffers,
    ) -> Result<(), StarError>;
    /// Validates resized arrays (`check_sizes`).
    fn check_sizes(
        &mut self,
        bufs: &mut HydroFlagBuffers,
    ) -> Result<(), StarError>;
    /// Updates chemical variable name metadata (`set_chem_names`).
    fn set_chem_names(&mut self, bufs: &mut HydroFlagBuffers);
}

fn shift_del_rows(
    xs: &mut [f64],
    cols: usize,
    nz: usize,
    nvar_hydro_old: usize,
    i_var: usize,
) {
    if cols < nz || xs.len() < nz * nvar_hydro_old {
        return;
    }
    for j in (i_var + 1)..nvar_hydro_old {
        for k in 0..nz {
            let base = k * nvar_hydro_old;
            xs[base + (j - 1)] = xs[base + j];
        }
    }
}

fn shift_del_cell_inner(
    xs: &mut [f64],
    cols: usize,
    nz: usize,
    nvar_hydro_old: usize,
    i_var: usize,
) {
    if cols < nz || xs.len() < nz * nvar_hydro_old {
        return;
    }
    for j in (i_var + 1)..nvar_hydro_old {
        for k in 0..nz {
            let base = k * nvar_hydro_old;
            xs[base + (j - 1)] = xs[base + j];
        }
    }
}

fn shift_insert_rows(
    xs: &mut [f64],
    cols: usize,
    nz: usize,
    nvar_hydro: usize,
    i_var: usize,
) {
    if cols < nz || xs.len() < nz * nvar_hydro || i_var >= nvar_hydro {
        return;
    }
    for j in ((i_var + 1)..nvar_hydro).rev() {
        for k in 0..nz {
            let base = k * nvar_hydro;
            xs[base + j] = xs[base + (j - 1)];
        }
    }
    for k in 0..nz {
        xs[k * nvar_hydro + i_var] = 0.0;
    }
}

// ===========================================================================
// 1-2. set_RTI_flag::{del, insert} (star/private/set_flags.f90:267-286)
// ===========================================================================

/// `set_RTI_flag::del` (`star/private/set_flags.f90:267-275`): shifts variables
/// above `i_alpha_rti` down by one slot before shrinking `nvar_hydro`.
pub fn set_rti_flag_del(
    xs: &mut [f64],
    cols: usize,
    nz: usize,
    nvar_hydro_old: usize,
    i_alpha_rti: usize,
) {
    shift_del_rows(xs, cols, nz, nvar_hydro_old, i_alpha_rti);
}

/// `set_RTI_flag::insert` (`star/private/set_flags.f90:277-286`): shifts
/// variables at or above `i_alpha_rti` up by one slot and zeroes `i_alpha_rti`.
pub fn set_rti_flag_insert(
    xs: &mut [f64],
    cols: usize,
    nz: usize,
    nvar_hydro: usize,
    i_alpha_rti: usize,
) {
    shift_insert_rows(xs, cols, nz, nvar_hydro, i_alpha_rti);
}

// ===========================================================================
// 3. set_TDC_to_RSP2_mesh (star/private/set_flags.f90:291-322)
// ===========================================================================

/// Remeshes a model to the `TDC_pulsations` / `RSP2` grid and recomputes
/// `q`/`dq`, `m`/`dm`, `dm_bar`, and hydro variables
/// (`set_TDC_to_RSP2_mesh`, `star/private/set_flags.f90:291-322`).
///
/// Takes the remesher as a callback, so tests can supply their own;
/// [`set_tdc_to_rsp2_mesh`] passes `remesh_for_TDC_pulsations`.
///
/// # Errors
/// Propagates any error from `remesh_for_tdc_pulsations` or `set_vars`.
pub fn set_tdc_to_rsp2_mesh_with_remesh<F>(
    model: &mut StarModel,
    remesh_for_tdc_pulsations: F,
) -> Result<(), StarError>
where
    F: FnOnce(&mut StarModel) -> Result<(), StarError>,
{
    remesh_for_tdc_pulsations(model)?;
    model.set_qs()?;
    model.set_m_and_dm();
    model.set_dm_bar();
    set_vars(model)
}

/// `set_TDC_to_RSP2_mesh` (`star/private/set_flags.f90:291-322`): writes
/// `'doing automatic RSP style remesh for TDC Pulsations'`, then
/// `remesh_for_TDC_pulsations` (`star/private/tdc_hydro_support.f90:37-499`),
/// `set_qs`, `set_m_and_dm`, `set_dm_bar` and `set_vars`.
///
/// `TDC_hydro_nz`, `TDC_hydro_nz_outer`, `TDC_hydro_T_anchor`,
/// `TDC_hydro_dq_1_factor` and `remesh_for_TDC_pulsations_log_core_zoning`
/// keep their defaults (`star/defaults/controls.defaults:6545-6551`):
/// `SPYRES` rejects an inlist that sets them (`#147`).
///
/// # Errors
/// Propagates any error from `remesh_for_TDC_pulsations` or `set_vars`.
pub fn set_tdc_to_rsp2_mesh(model: &mut StarModel) -> Result<(), StarError> {
    println!(" doing automatic RSP style remesh for TDC Pulsations");
    let ctrl = crate::hydro::tdc_hydro_unwired::TdcRemeshControls {
        use_mass_interp_face_values: model
            .controls
            .tdc_hydro_use_mass_interp_face_values,
        ..Default::default()
    };
    set_tdc_to_rsp2_mesh_with_remesh(model, |m| {
        crate::hydro::tdc_hydro_unwired::remesh_for_tdc_pulsations(m, &ctrl)
    })
}

// ===========================================================================
// 4-7. set_RSP2_flag::{insert1, remove1, del, insert}
//      (star/private/set_flags.f90:426-471)
// ===========================================================================

/// `set_RSP2_flag::insert1` (`star/private/set_flags.f90:426-437`): inserts
/// slot `i_var` into `xh`, `xh_start`, zeroes `xh[i_var, 0..nz]`, and updates
/// `xh_old` when `generations > 1`.
pub fn set_rsp2_flag_insert1(bufs: &mut HydroFlagBuffers, i_var: usize) {
    let nz = bufs.nz;
    let nvar = bufs.nvar_hydro;
    set_rsp2_flag_insert(&mut bufs.xh, bufs.xh_cols, nz, nvar, i_var);
    set_rsp2_flag_insert(&mut bufs.xh_start, bufs.xh_cols, nz, nvar, i_var);
    if i_var < nvar && bufs.xh.len() >= nz * nvar {
        for k in 0..nz {
            bufs.xh[k * nvar + i_var] = 0.0;
        }
    }
    if bufs.generations > 1 {
        if let Some(ref mut xh_old) = bufs.xh_old {
            set_rsp2_flag_insert(xh_old, bufs.xh_old_cols, nz, nvar, i_var);
        }
    }
}

/// `set_RSP2_flag::remove1` (`star/private/set_flags.f90:439-446`): removes
/// slot `i_remove` from `xh`, `xh_start`, and `xh_old` when `generations > 1`.
pub fn set_rsp2_flag_remove1(bufs: &mut HydroFlagBuffers, i_remove: usize) {
    let nz = bufs.nz;
    let nvar_old = bufs.nvar_hydro_old;
    set_rsp2_flag_del(&mut bufs.xh, bufs.xh_cols, nz, nvar_old, i_remove);
    set_rsp2_flag_del(&mut bufs.xh_start, bufs.xh_cols, nz, nvar_old, i_remove);
    if bufs.generations > 1 {
        if let Some(ref mut xh_old) = bufs.xh_old {
            set_rsp2_flag_del(xh_old, bufs.xh_old_cols, nz, nvar_old, i_remove);
        }
    }
}

/// `set_RSP2_flag::del` (`star/private/set_flags.f90:448-458`): deletes column
/// row `i_var` from `xs` if `cols >= nz`.
pub fn set_rsp2_flag_del(
    xs: &mut [f64],
    cols: usize,
    nz: usize,
    nvar_hydro_old: usize,
    i_var: usize,
) {
    shift_del_cell_inner(xs, cols, nz, nvar_hydro_old, i_var);
}

/// `set_RSP2_flag::insert` (`star/private/set_flags.f90:460-471`): inserts zeroed
/// row `i_var` into `xs` if `cols >= nz`.
pub fn set_rsp2_flag_insert(
    xs: &mut [f64],
    cols: usize,
    nz: usize,
    nvar_hydro: usize,
    i_var: usize,
) {
    shift_insert_rows(xs, cols, nz, nvar_hydro, i_var);
}

// ===========================================================================
// 8-11. set_RSP_flag::{insert1, remove1, del, insert}
//       (star/private/set_flags.f90:529-573)
// ===========================================================================

/// `set_RSP_flag::insert1` (`star/private/set_flags.f90:529-539`): inserts
/// slot `i_var` into `xh`, `xh_start`, zeroes `xh[i_var, 0..nz]`, and updates
/// `xh_old` when `generations > 1`.
pub fn set_rsp_flag_insert1(bufs: &mut HydroFlagBuffers, i_var: usize) {
    let nz = bufs.nz;
    let nvar = bufs.nvar_hydro;
    set_rsp_flag_insert(&mut bufs.xh, bufs.xh_cols, nz, nvar, i_var);
    set_rsp_flag_insert(&mut bufs.xh_start, bufs.xh_cols, nz, nvar, i_var);
    if i_var < nvar && bufs.xh.len() >= nz * nvar {
        for k in 0..nz {
            bufs.xh[k * nvar + i_var] = 0.0;
        }
    }
    if bufs.generations > 1 {
        if let Some(ref mut xh_old) = bufs.xh_old {
            set_rsp_flag_insert(xh_old, bufs.xh_old_cols, nz, nvar, i_var);
        }
    }
}

/// `set_RSP_flag::remove1` (`star/private/set_flags.f90:541-548`): removes
/// slot `i_remove` from `xh`, `xh_start`, and `xh_old` when `generations > 1`.
pub fn set_rsp_flag_remove1(bufs: &mut HydroFlagBuffers, i_remove: usize) {
    let nz = bufs.nz;
    let nvar_old = bufs.nvar_hydro_old;
    set_rsp_flag_del(&mut bufs.xh, bufs.xh_cols, nz, nvar_old, i_remove);
    set_rsp_flag_del(&mut bufs.xh_start, bufs.xh_cols, nz, nvar_old, i_remove);
    if bufs.generations > 1 {
        if let Some(ref mut xh_old) = bufs.xh_old {
            set_rsp_flag_del(xh_old, bufs.xh_old_cols, nz, nvar_old, i_remove);
        }
    }
}

/// `set_RSP_flag::del` (`star/private/set_flags.f90:550-560`): deletes row
/// `i_var` from `xs` if `cols >= nz`.
pub fn set_rsp_flag_del(
    xs: &mut [f64],
    cols: usize,
    nz: usize,
    nvar_hydro_old: usize,
    i_var: usize,
) {
    shift_del_cell_inner(xs, cols, nz, nvar_hydro_old, i_var);
}

/// `set_RSP_flag::insert` (`star/private/set_flags.f90:562-573`): inserts zeroed
/// row `i_var` into `xs` if `cols >= nz`.
pub fn set_rsp_flag_insert(
    xs: &mut [f64],
    cols: usize,
    nz: usize,
    nvar_hydro: usize,
    i_var: usize,
) {
    shift_insert_rows(xs, cols, nz, nvar_hydro, i_var);
}

// ===========================================================================
// 12-13. set_w_div_wc_flag::{del, insert} (star/private/set_flags.f90:624-643)
// ===========================================================================

/// `set_w_div_wc_flag::del` (`star/private/set_flags.f90:624-632`): removes
/// `i_w_div_wc` before `nvar_hydro` shrinks.
pub fn set_w_div_wc_flag_del(
    xs: &mut [f64],
    cols: usize,
    nz: usize,
    nvar_hydro_old: usize,
    i_w_div_wc: usize,
) {
    shift_del_rows(xs, cols, nz, nvar_hydro_old, i_w_div_wc);
}

/// `set_w_div_wc_flag::insert` (`star/private/set_flags.f90:634-643`): opens and
/// zeroes `i_w_div_wc` after `nvar_hydro` expands.
pub fn set_w_div_wc_flag_insert(
    xs: &mut [f64],
    cols: usize,
    nz: usize,
    nvar_hydro: usize,
    i_w_div_wc: usize,
) {
    shift_insert_rows(xs, cols, nz, nvar_hydro, i_w_div_wc);
}

// ===========================================================================
// 14-16. set_j_rot_flag and ::{del, insert} (star/private/set_flags.f90:648-715)
// ===========================================================================

/// `set_j_rot_flag::del` (`star/private/set_flags.f90:694-702`): removes
/// `i_j_rot` before `nvar_hydro` shrinks.
pub fn set_j_rot_flag_del(
    xs: &mut [f64],
    cols: usize,
    nz: usize,
    nvar_hydro_old: usize,
    i_j_rot: usize,
) {
    shift_del_rows(xs, cols, nz, nvar_hydro_old, i_j_rot);
}

/// `set_j_rot_flag::insert` (`star/private/set_flags.f90:704-713`): opens and
/// zeroes `i_j_rot` after `nvar_hydro` expands.
pub fn set_j_rot_flag_insert(
    xs: &mut [f64],
    cols: usize,
    nz: usize,
    nvar_hydro: usize,
    i_j_rot: usize,
) {
    shift_insert_rows(xs, cols, nz, nvar_hydro, i_j_rot);
}

/// Toggles `j_rot_flag` and reallocates/shifts `xh`, `xh_start`, and `xh_old`
/// (`set_j_rot_flag`, `star/private/set_flags.f90:648-715`).
///
/// # Errors
/// Propagates errors from [`JRotFlagHooks::set_var_info`],
/// [`JRotFlagHooks::update_nvar_allocs`], or [`JRotFlagHooks::check_sizes`].
pub fn set_j_rot_flag(
    bufs: &mut HydroFlagBuffers,
    j_rot_flag: bool,
    hooks: &mut dyn JRotFlagHooks,
) -> Result<(), StarError> {
    if bufs.j_rot_flag == j_rot_flag {
        return Ok(());
    }
    let nz = bufs.nz;
    bufs.j_rot_flag = j_rot_flag;
    bufs.nvar_hydro_old = bufs.nvar_hydro;

    if !j_rot_flag {
        let i_j_rot = bufs.i_j_rot;
        set_j_rot_flag_del(
            &mut bufs.xh,
            bufs.xh_cols,
            nz,
            bufs.nvar_hydro_old,
            i_j_rot,
        );
        set_j_rot_flag_del(
            &mut bufs.xh_start,
            bufs.xh_cols,
            nz,
            bufs.nvar_hydro_old,
            i_j_rot,
        );
        if bufs.generations > 1 {
            if let Some(ref mut xh_old) = bufs.xh_old {
                set_j_rot_flag_del(
                    xh_old,
                    bufs.xh_old_cols,
                    nz,
                    bufs.nvar_hydro_old,
                    i_j_rot,
                );
            }
        }
    }

    hooks.set_var_info(bufs)?;
    hooks.update_nvar_allocs(bufs)?;
    hooks.check_sizes(bufs)?;

    if j_rot_flag {
        let i_j_rot = bufs.i_j_rot;
        let nvar = bufs.nvar_hydro;
        set_j_rot_flag_insert(&mut bufs.xh, bufs.xh_cols, nz, nvar, i_j_rot);
        set_j_rot_flag_insert(
            &mut bufs.xh_start,
            bufs.xh_cols,
            nz,
            nvar,
            i_j_rot,
        );
        if i_j_rot < nvar && bufs.xh.len() >= nz * nvar {
            for k in 0..nz {
                bufs.xh[k * nvar + i_j_rot] = 0.0;
            }
        }
        if bufs.generations > 1 {
            if let Some(ref mut xh_old) = bufs.xh_old {
                set_j_rot_flag_insert(
                    xh_old,
                    bufs.xh_old_cols,
                    nz,
                    nvar,
                    i_j_rot,
                );
            }
        }
    }

    hooks.set_chem_names(bufs);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::{StarControls, StarJobControls};
    use crate::init::zams::load_zams_model;

    struct TestJRotHooks;

    impl JRotFlagHooks for TestJRotHooks {
        fn set_var_info(
            &mut self,
            bufs: &mut HydroFlagBuffers,
        ) -> Result<(), StarError> {
            if bufs.j_rot_flag {
                bufs.nvar_hydro += 1;
                bufs.i_j_rot = bufs.nvar_hydro - 1;
            } else {
                bufs.nvar_hydro -= 1;
            }
            Ok(())
        }

        fn update_nvar_allocs(
            &mut self,
            bufs: &mut HydroFlagBuffers,
        ) -> Result<(), StarError> {
            let old = bufs.nvar_hydro_old;
            let new = bufs.nvar_hydro;
            let nz = bufs.nz;
            let resize_mat = |src: &[f64]| -> Vec<f64> {
                let mut dst = vec![0.0; nz * new];
                let copy = old.min(new);
                for k in 0..nz {
                    for j in 0..copy {
                        dst[k * new + j] = src[k * old + j];
                    }
                }
                dst
            };
            bufs.xh = resize_mat(&bufs.xh);
            bufs.xh_start = resize_mat(&bufs.xh_start);
            if let Some(ref old_buf) = bufs.xh_old {
                if bufs.xh_old_cols >= nz {
                    bufs.xh_old = Some(resize_mat(old_buf));
                }
            }
            Ok(())
        }

        fn check_sizes(
            &mut self,
            _bufs: &mut HydroFlagBuffers,
        ) -> Result<(), StarError> {
            Ok(())
        }

        fn set_chem_names(&mut self, _bufs: &mut HydroFlagBuffers) {}
    }

    #[test]
    fn column_shift_helpers_for_rti_w_div_wc_rsp_and_rsp2() {
        let mut xh = vec![1.0, 2.0, 3.0, 11.0, 12.0, 13.0];
        set_rti_flag_del(&mut xh, 2, 2, 3, 1);
        assert_eq!(xh[0], 1.0);
        assert_eq!(xh[1], 3.0);
        assert_eq!(xh[3], 11.0);
        assert_eq!(xh[4], 13.0);

        let mut xh_ins = vec![1.0, 3.0, 0.0, 11.0, 13.0, 0.0];
        set_rti_flag_insert(&mut xh_ins, 2, 2, 3, 1);
        assert_eq!(xh_ins, vec![1.0, 0.0, 3.0, 11.0, 0.0, 13.0]);

        let mut xh_w = vec![1.0, 3.0, 0.0];
        set_w_div_wc_flag_insert(&mut xh_w, 1, 1, 3, 1);
        assert_eq!(xh_w, vec![1.0, 0.0, 3.0]);
        set_w_div_wc_flag_del(&mut xh_w, 1, 1, 3, 1);
        assert_eq!(xh_w[..2], [1.0, 3.0]);

        let mut bufs = HydroFlagBuffers {
            nz: 2,
            nvar_hydro_old: 3,
            nvar_hydro: 4,
            generations: 2,
            xh: vec![1.0, 2.0, 3.0, 0.0, 10.0, 20.0, 30.0, 0.0],
            xh_start: vec![1.0, 2.0, 3.0, 0.0, 10.0, 20.0, 30.0, 0.0],
            xh_old: Some(vec![1.0, 2.0, 3.0, 0.0, 10.0, 20.0, 30.0, 0.0]),
            xh_old_cols: 2,
            xh_cols: 2,
            ..HydroFlagBuffers::default()
        };
        set_rsp2_flag_insert1(&mut bufs, 1);
        assert_eq!(bufs.xh[..4], [1.0, 0.0, 2.0, 3.0]);
        set_rsp2_flag_remove1(
            &mut HydroFlagBuffers {
                nvar_hydro_old: 4,
                ..bufs.clone()
            },
            1,
        );

        let mut rsp_bufs = bufs.clone();
        set_rsp_flag_insert1(&mut rsp_bufs, 2);
        assert_eq!(rsp_bufs.xh[..4], [1.0, 0.0, 0.0, 2.0]);
        rsp_bufs.nvar_hydro_old = 4;
        set_rsp_flag_remove1(&mut rsp_bufs, 2);
        assert_eq!(rsp_bufs.xh[..2], [1.0, 0.0]);
    }

    #[test]
    fn set_j_rot_flag_round_trips_and_guards_tdc_remesh() {
        let mut bufs = HydroFlagBuffers {
            nz: 2,
            nvar_hydro_old: 2,
            nvar_hydro: 2,
            generations: 2,
            xh: vec![1.0, 2.0, 10.0, 20.0],
            xh_start: vec![1.0, 2.0, 10.0, 20.0],
            xh_old: Some(vec![1.0, 2.0, 10.0, 20.0]),
            xh_old_cols: 2,
            xh_cols: 2,
            j_rot_flag: false,
            ..HydroFlagBuffers::default()
        };
        let mut hooks = TestJRotHooks;
        set_j_rot_flag(&mut bufs, true, &mut hooks).expect("enable j_rot");
        assert!(bufs.j_rot_flag);
        assert_eq!(bufs.nvar_hydro, 3);
        assert_eq!(bufs.xh, vec![1.0, 2.0, 0.0, 10.0, 20.0, 0.0]);
        set_j_rot_flag(&mut bufs, false, &mut hooks).expect("disable j_rot");
        assert!(!bufs.j_rot_flag);
        assert_eq!(bufs.xh, vec![1.0, 2.0, 10.0, 20.0]);

        let mut model = load_zams_model(
            StarControls {
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("1 Msun ZAMS should load");
        set_tdc_to_rsp2_mesh_with_remesh(&mut model, |_| Ok(()))
            .expect("remesh post-step");
    }
}
