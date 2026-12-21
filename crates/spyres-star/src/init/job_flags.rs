// SPDX-License-Identifier: GPL-3.0-or-later
//! The `&star_job` flag changes of `do_star_job_controls_after`
//! (`star/job/run_star_support.f90:2056-2136`) and the `set_flags` routines
//! they call (`star/private/set_flags.f90`).
//!
//! Upstream reads the flags from the model file (`read_model.f90:344-351`)
//! or builds the model with its current flags, and only then applies the
//! `change_*` / `change_initial_*` requests, in this order: `v_flag` on,
//! `u_flag` on, `v_flag` off, `u_flag` off, `RTI_flag`, `RSP2_flag`,
//! `RSP_flag`, `w_div_wc_flag`, `j_rot_flag`, `D_omega_flag`,
//! `am_nu_rot_flag`, `rotation_flag`. Each routine returns at once when the
//! flag already has the requested value. The `write(*,*) 'new_v_flag', ...`
//! lines before each call are reproduced; `D_omega_flag` and
//! `am_nu_rot_flag` have none.
//!
//! The per-cell arrays (`v`, `u`, `omega`, ...) are SPYRES's primary state
//! and `xh` is packed from them, so the column insertions and deletions of
//! upstream's `insert`/`del` are carried by the arrays. `set_v_flag` and
//! `set_u_flag` work on `xh` itself ([`StarModel::set_v_flag`],
//! [`StarModel::set_u_flag`]); `xh` is packed from the arrays first.
//!
//! The `j_rot_flag` controls (`change_j_rot_flag`, `change_initial_j_rot_flag`,
//! `new_j_rot_flag`) and `use_w_div_wc_flag_with_rotation` /
//! `use_j_rot_flag_with_rotation` are development controls
//! (`star/defaults/star_job_dev.defaults:67-95`), read as upstream reads them
//! (`star/job/run_star_support.f90:2112-2116`, `star/private/set_flags.f90:774-782`).

use crate::controls::StarError;
use crate::state::model::StarModel;

/// The flag changes of `do_star_job_controls_after`
/// (`star/job/run_star_support.f90:2056-2136`), except `RSP2_flag` and
/// `RSP_flag`, which the caller applies in their place in that order.
///
/// `restart` is upstream's `restart` argument: the `change_initial_*` forms
/// apply only to a fresh start.
///
/// # Errors
/// As [`StarModel::set_v_flag`] and [`StarModel::set_u_flag`].
pub(crate) fn do_star_job_v_u_rti_flags(
    model: &mut StarModel,
    restart: bool,
) -> Result<(), StarError> {
    let job = model.job.clone();
    // `run_star_support.f90:2056-2085`: add new before removing old so the
    // new variables can take their initial values from the old.
    let change_v = job.change_v_flag || (job.change_initial_v_flag && !restart);
    let change_u = job.change_u_flag || (job.change_initial_u_flag && !restart);
    if change_v || change_u {
        prepare_xh_for_flag_change(model);
        if change_v && job.new_v_flag {
            write_new_flag("new_v_flag", job.new_v_flag);
            model.set_v_flag(job.new_v_flag)?;
        }
        if change_u && job.new_u_flag {
            write_new_flag("new_u_flag", job.new_u_flag);
            model.set_u_flag(job.new_u_flag)?;
        }
        if change_v && !job.new_v_flag {
            write_new_flag("new_v_flag", job.new_v_flag);
            model.set_v_flag(job.new_v_flag)?;
        }
        if change_u && !job.new_u_flag {
            write_new_flag("new_u_flag", job.new_u_flag);
            model.set_u_flag(job.new_u_flag)?;
        }
    }
    // `run_star_support.f90:2087-2092`.
    if job.change_rti_flag || (job.change_initial_rti_flag && !restart) {
        write_new_flag("new_RTI_flag", job.new_rti_flag);
        set_rti_flag(model, job.new_rti_flag);
    }
    Ok(())
}

/// The `RSP2_flag` and `RSP_flag` changes of `do_star_job_controls_after`
/// (`star/job/run_star_support.f90:2094-2106`), between `RTI_flag` and
/// `w_div_wc_flag`.
///
/// # Errors
/// As [`set_rsp2_flag`] and [`set_rsp_flag`].
pub(crate) fn do_star_job_rsp_flags(
    model: &mut StarModel,
    restart: bool,
) -> Result<(), StarError> {
    let rsp2 = model.controls.rsp2.clone();
    if rsp2.change_rsp2_flag || (rsp2.change_initial_rsp2_flag && !restart) {
        write_new_flag("new_RSP2_flag", rsp2.new_rsp2_flag);
        set_rsp2_flag(model, rsp2.new_rsp2_flag)?;
    }
    if rsp2.change_rsp_flag || (rsp2.change_initial_rsp_flag && !restart) {
        write_new_flag("new_RSP_flag", rsp2.new_rsp_flag);
        set_rsp_flag(model, rsp2.new_rsp_flag)?;
    }
    Ok(())
}

/// `set_RSP2_flag` (`star/private/set_flags.f90:324-473`).
///
/// Turning it on inserts `w` and `Hp` (`:371-387`): `w = sqrt(max(0,
/// Et_RSP))` when `RSP_flag` is set, else from the face `mlt_vc` when the
/// model has it, else the error `'set_rsp2_flag true requires mlt_vc'`;
/// `Hp` starts at 0 for `set_RSP2_vars`. It then turns `RSP_flag` off,
/// `v_flag` on, runs `set_vars` and `set_RSP2_vars`, and under
/// `RSP2_remesh_when_load` remeshes with `remesh_for_RSP2`, `set_qs`,
/// `set_m_and_dm`, `set_dm_bar` and `set_vars` (`:396-420`). Turning it off
/// removes the two variables. The per-cell arrays carry `w` and `Hp`
/// (`aux.rsp.w`, `aux.rsp.hp_face`), so the `xh` column moves of `insert1`
/// and `remove1` are the layout change of `set_var_info`.
///
/// # Errors
/// The `mlt_vc` error above, and the errors of the routines it calls.
pub(crate) fn set_rsp2_flag(
    model: &mut StarModel,
    rsp2_flag: bool,
) -> Result<(), StarError> {
    if model.controls.rsp2_flag == rsp2_flag {
        return Ok(());
    }
    model.with_internal_controls_diff(
        "set_flags:rsp2_flag",
        "star/private/set_flags.f90",
        |c| c.rsp2_flag = rsp2_flag,
    );
    set_var_info(model);
    println!(" set_RSP2 variables and equations");
    if rsp2_flag {
        let nz = model.nz;
        model.aux.rsp.resize(nz);
        if model.controls.rsp_flag {
            // `:375-378`.
            for k in 0..nz {
                model.aux.rsp.w[k] =
                    spyres_math::f_max_mesa(0.0, model.aux.rsp.et_rsp[k])
                        .sqrt();
            }
        } else if model.aux.have_mlt_vc {
            // `:379-383`.
            for k in 0..nz.saturating_sub(1) {
                model.aux.rsp.w[k] = 0.5 * (model.mlt_vc[k] + model.mlt_vc[k + 1])
                    / spyres_const::SQRT_2_DIV_3;
            }
            if nz > 0 {
                model.aux.rsp.w[nz - 1] =
                    0.5 * model.mlt_vc[nz - 1] / spyres_const::SQRT_2_DIV_3;
            }
        } else {
            println!(" set_rsp2_flag true requires mlt_vc");
            return Err(StarError::InvalidInput(String::from(
                "set_rsp2_flag true requires mlt_vc \
                 (star/private/set_flags.f90:384-387)",
            )));
        }
        // `insert1(s% i_Hp)  ! will be initialized by set_RSP2_vars` (`:388`).
        model.aux.rsp.hp_face[..nz].fill(0.0);
        // `insert(s% xh_old, i_var)` gives the new rows 0 when
        // `generations > 1` (`:433-435`).
        if model.generations > 1 {
            model.aux.et_rsp_old.clear();
            model.aux.et_rsp_old.resize(nz, 0.0);
        }
    }
    if !rsp2_flag {
        return Ok(());
    }
    // `:396-399`.
    if model.controls.rsp_flag {
        set_rsp_flag(model, false)?;
    }
    // `:401-402`.
    prepare_xh_for_flag_change(model);
    model.set_v_flag(true)?;
    // `:404-408`.
    crate::hydro::vars::set_vars(model)?;
    crate::rsp::rsp2_ad::update_rsp2_vars_ad(model)?;
    // `:410-420`.
    if model.controls.rsp2.remesh_when_load {
        println!(" doing automatic remesh for RSP2");
        crate::rsp::rsp2_remesh::remesh_for_rsp2(model)?;
        model.set_qs()?;
        model.set_m_and_dm();
        model.set_dm_bar();
        crate::hydro::vars::set_vars(model)?;
    }
    Ok(())
}

/// `set_RSP_flag` (`star/private/set_flags.f90:476-575`). Turning it on
/// removes `L` and inserts `Et_RSP`, `erad_RSP` and `Fr_RSP` at 0, then
/// turns `v_flag` on; turning it off removes the three and inserts `L`
/// from `s% L` (`:494-519`). The per-cell arrays carry the variables, so
/// the `xh` moves are the layout change of `set_var_info`.
///
/// # Errors
/// As [`StarModel::set_v_flag`].
pub(crate) fn set_rsp_flag(
    model: &mut StarModel,
    rsp_flag: bool,
) -> Result<(), StarError> {
    if model.controls.rsp_flag == rsp_flag {
        return Ok(());
    }
    model.with_internal_controls_diff(
        "set_flags:rsp_flag",
        "star/private/set_flags.f90",
        |c| c.rsp_flag = rsp_flag,
    );
    set_var_info(model);
    if rsp_flag {
        let nz = model.nz;
        model.aux.rsp.resize(nz);
        model.aux.rsp.et_rsp[..nz].fill(0.0);
        model.aux.rsp.erad_rsp[..nz].fill(0.0);
        model.aux.rsp.fr_rsp[..nz].fill(0.0);
        // The burning-zone history values were set by non-`RSP` steps
        // (`crate::io::report::summaries::eval_epsnuc_zones_checked`).
        model.aux.burn_zone_mass_non_rsp_computed = true;
        // `:521`.
        prepare_xh_for_flag_change(model);
        model.set_v_flag(true)?;
    }
    Ok(())
}

/// The flag changes of `do_star_job_controls_after` after `RSP_flag`
/// (`star/job/run_star_support.f90:2101-2136`): `w_div_wc_flag`,
/// `j_rot_flag`, `D_omega_flag`, `am_nu_rot_flag` and `rotation_flag`.
pub(crate) fn do_star_job_rotation_flags(model: &mut StarModel, restart: bool) {
    let job = model.job.clone();
    // `run_star_support.f90:2101-2106`.
    if job.change_w_div_wc_flag
        || (job.change_initial_w_div_wc_flag && !restart)
    {
        write_new_flag("new_w_div_wc_flag", job.new_w_div_wc_flag);
        star_set_w_div_wc_flag(model, job.new_w_div_wc_flag);
    }
    // `run_star_support.f90:2112-2116`.
    if job.change_j_rot_flag || (job.change_initial_j_rot_flag && !restart) {
        write_new_flag("new_j_rot_flag", job.new_j_rot_flag);
        star_set_j_rot_flag(model, job.new_j_rot_flag);
    }
    // `run_star_support.f90:2115-2125`.
    if job.change_d_omega_flag || (job.change_initial_d_omega_flag && !restart)
    {
        set_d_omega_flag(model, job.new_d_omega_flag);
    }
    if job.change_am_nu_rot_flag
        || (job.change_initial_am_nu_rot_flag && !restart)
    {
        set_am_nu_rot_flag(model, job.new_am_nu_rot_flag);
    }
    // `run_star_support.f90:2127-2132`.
    if job.change_rotation_flag
        || (job.change_initial_rotation_flag && !restart)
    {
        write_new_flag("new_rotation_flag", job.new_rotation_flag);
        star_set_rotation_flag(model, job.new_rotation_flag);
    }
}

/// `write(*,*) name, flag` (list-directed: a leading blank, then `T` or
/// `F` after one blank), as `do_star_job_controls_after` writes before each
/// flag change (`star/job/run_star_support.f90:2063-2132`).
fn write_new_flag(name: &str, flag: bool) {
    println!(" {name} {}", if flag { 'T' } else { 'F' });
}

/// `star_set_w_div_wc_flag` (`star/public/star_lib.f90:803-811`): writes
/// `"setting w_div_wc flag", w_div_wc_flag` and calls `set_w_div_wc_flag`.
pub(crate) fn star_set_w_div_wc_flag(model: &mut StarModel, flag: bool) {
    write_new_flag("setting w_div_wc flag", flag);
    set_w_div_wc_flag(model, flag);
}

/// `xh` packed from the per-cell arrays with the current layout, and
/// `xh_start` given the same shape, before [`StarModel::set_v_flag`] /
/// [`StarModel::set_u_flag`] move their columns. Upstream allocates both
/// with `nvar_hydro` rows (`alloc.f90`); the values `xh_start` holds here are
/// not read before the next step sets them.
fn prepare_xh_for_flag_change(model: &mut StarModel) {
    model.pack_xh();
    let n = model.nz * model.layout.nvar_hydro;
    if model.xh_start.len() != n {
        model.xh_start.clear();
        model.xh_start.resize(n, 0.0);
    }
}

/// Recomputes the variable layout after a flag change (`set_var_info`,
/// `alloc.f90:2301-2437`), which also sets `need_to_setvars`
/// (`alloc.f90:2435`).
fn set_var_info(model: &mut StarModel) {
    let old_nvar = model.layout.nvar_hydro;
    model.layout = crate::controls::VarLayout::from_controls(
        model.species,
        &model.controls,
    );
    if model.layout.nvar_hydro != old_nvar {
        model.set_prev_mesh_species_or_nvar_hydro_changed(true);
    }
    model.aux.need_to_setvars = true;
}

/// `set_RTI_flag` (`star/private/set_flags.f90:222-288`). Turning it on
/// inserts the `alpha_RTI` variable with `xh(i_alpha_RTI, 1:nz) = 0`
/// (`:256-258`), and in `xh_old` when `generations > 1` (`:259`); turning it
/// off removes the variable and leaves `alpha_RTI` alone.
pub(crate) fn set_rti_flag(model: &mut StarModel, rti_flag: bool) {
    if model.controls.rti_flag == rti_flag {
        return;
    }
    model.with_internal_controls_diff(
        "set_flags:rti_flag",
        "star/private/set_flags.f90",
        |c| c.rti_flag = rti_flag,
    );
    set_var_info(model);
    if rti_flag {
        let nz = model.nz;
        let aux = &mut model.aux;
        aux.alpha_rti_xh.clear();
        aux.alpha_rti_xh.resize(nz, 0.0);
        if model.generations > 1 {
            aux.alpha_rti_xh_old.clear();
            aux.alpha_rti_xh_old.resize(nz, 0.0);
        }
    }
}

/// `set_w_div_wc_flag` (`star/private/set_flags.f90:578-645`). The variable
/// inserted with `xh(i_w_div_wc, 1:nz) = 0` (`:612-614`) takes its value
/// from `w_div_w_crit_roche` when `xh` is packed before each solve
/// (`star/private/struct_burn_mix.f90:150-152`), so only the flag and the
/// layout change here.
pub(crate) fn set_w_div_wc_flag(model: &mut StarModel, w_div_wc_flag: bool) {
    if model.controls.w_div_wc_flag == w_div_wc_flag {
        return;
    }
    model.with_internal_controls_diff(
        "set_flags:w_div_wc_flag",
        "star/private/set_flags.f90:578-645",
        |c| c.w_div_wc_flag = w_div_wc_flag,
    );
    set_var_info(model);
}

/// `set_j_rot_flag` (`star/private/set_flags.f90:648-715`). As for
/// `w_div_wc`, the variable inserted with `xh(i_j_rot, 1:nz) = 0`
/// (`:683-687`) takes `j_rot` when `xh` is packed before each solve
/// (`star/private/struct_burn_mix.f90:154-155`), so the flag and the layout
/// change here.
pub(crate) fn set_j_rot_flag(model: &mut StarModel, j_rot_flag: bool) {
    if model.controls.j_rot_flag == j_rot_flag {
        return;
    }
    model.with_internal_controls_diff(
        "set_flags:j_rot_flag",
        "star/private/set_flags.f90:648-715",
        |c| c.j_rot_flag = j_rot_flag,
    );
    set_var_info(model);
}

/// `star_set_j_rot_flag` (`star/public/star_lib.f90:812-819`): writes
/// `"setting j_rot flag", j_rot_flag` and calls `set_j_rot_flag`.
pub(crate) fn star_set_j_rot_flag(model: &mut StarModel, flag: bool) {
    write_new_flag("setting j_rot flag", flag);
    set_j_rot_flag(model, flag);
}

/// `set_D_omega_flag` (`star/private/set_flags.f90:718-730`): a change of
/// flag zeroes `D_omega(1:nz)`.
pub(crate) fn set_d_omega_flag(model: &mut StarModel, d_omega_flag: bool) {
    if model.controls.d_omega_flag == d_omega_flag {
        return;
    }
    model.with_internal_controls_diff(
        "set_flags:d_omega_flag",
        "star/private/set_flags.f90:718-730",
        |c| c.d_omega_flag = d_omega_flag,
    );
    let nz = model.nz;
    model.aux.rotmix.d_omega.resize(nz, 0.0);
    model.aux.rotmix.d_omega[..nz].fill(0.0);
}

/// `set_am_nu_rot_flag` (`star/private/set_flags.f90:733-745`): a change of
/// flag zeroes `am_nu_rot(1:nz)`.
pub(crate) fn set_am_nu_rot_flag(model: &mut StarModel, am_nu_rot_flag: bool) {
    if model.controls.am_nu_rot_flag == am_nu_rot_flag {
        return;
    }
    model.with_internal_controls_diff(
        "set_flags:am_nu_rot_flag",
        "star/private/set_flags.f90:733-745",
        |c| c.am_nu_rot_flag = am_nu_rot_flag,
    );
    let nz = model.nz;
    model.aux.am_nu_rot.resize(nz, 0.0);
    model.aux.am_nu_rot[..nz].fill(0.0);
}

/// `star_set_rotation_flag` (`star/public/star_lib.f90:894-914`):
/// `set_rotation_flag`, then `set_rotation_info(s, .false., ierr)` when
/// rotation was off and is turned on.
pub(crate) fn star_set_rotation_flag(
    model: &mut StarModel,
    rotation_flag: bool,
) {
    if rotation_flag {
        crate::controls::job_rotation::set_rotation_flag_on(model);
    } else {
        set_rotation_flag_off(model);
    }
}

/// `set_rotation_flag(id, .false., ierr)` (`star/private/set_flags.f90:
/// 748-772`): zeroes `omega`, `j_rot`, `D_omega` and `am_nu_rot`, then turns
/// `w_div_wc_flag` and `j_rot_flag` off.
fn set_rotation_flag_off(model: &mut StarModel) {
    if !model.controls.rotation_flag {
        return;
    }
    model.with_internal_controls_diff(
        "set_flags:rotation_flag:off",
        "star/private/set_flags.f90:748-772",
        |c| c.rotation_flag = false,
    );
    let nz = model.nz;
    model.omega[..nz].fill(0.0);
    model.j_rot[..nz].fill(0.0);
    model.aux.rotmix.d_omega.resize(nz, 0.0);
    model.aux.rotmix.d_omega[..nz].fill(0.0);
    model.aux.am_nu_rot.resize(nz, 0.0);
    model.aux.am_nu_rot[..nz].fill(0.0);
    set_w_div_wc_flag(model, false);
    set_j_rot_flag(model, false);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::{StarControls, StarJobControls};

    fn star(job: StarJobControls) -> StarModel {
        StarModel::new(3, vec![1, 2], job, StarControls::default())
    }

    /// `set_rotation_flag(.true.)` turns `w_div_wc_flag` and then
    /// `j_rot_flag` on under the `use_*_with_rotation` controls, numbering
    /// `j_rot` after `w_div_wc` (`set_flags.f90:774-782`,
    /// `alloc.f90:2359-2369`); `set_rotation_flag(.false.)` turns both off
    /// (`set_flags.f90:766-772`).
    #[test]
    fn rotation_with_use_flags_turns_w_div_wc_and_j_rot_on_and_off() {
        let mut m = star(StarJobControls {
            use_w_div_wc_flag_with_rotation: true,
            use_j_rot_flag_with_rotation: true,
            ..StarJobControls::default()
        });
        let nvar0 = m.layout.nvar_hydro;
        crate::controls::job_rotation::set_flags_rotation_flag_on(&mut m);
        assert!(m.controls.w_div_wc_flag && m.controls.j_rot_flag);
        assert_eq!(m.layout.i_w_div_wc, Some(nvar0));
        assert_eq!(m.layout.i_j_rot, Some(nvar0 + 1));
        assert_eq!(m.layout.i_dj_rot_dt, Some(nvar0 + 1));
        assert_eq!(m.layout.nvar_hydro, nvar0 + 2);
        set_rotation_flag_off(&mut m);
        assert!(!m.controls.w_div_wc_flag && !m.controls.j_rot_flag);
        assert_eq!(m.layout.i_j_rot, None);
        assert_eq!(m.layout.nvar_hydro, nvar0);
    }

    /// `j_rot_flag` alone does not come with rotation unless
    /// `use_w_div_wc_flag_with_rotation` is also set
    /// (`set_flags.f90:774-782`); `change_j_rot_flag` sets it directly
    /// (`run_star_support.f90:2112-2116`).
    #[test]
    fn j_rot_flag_needs_w_div_wc_with_rotation_or_change_j_rot_flag() {
        let mut m = star(StarJobControls {
            use_j_rot_flag_with_rotation: true,
            ..StarJobControls::default()
        });
        crate::controls::job_rotation::set_flags_rotation_flag_on(&mut m);
        assert!(!m.controls.j_rot_flag);
        let mut m = star(StarJobControls {
            change_initial_j_rot_flag: true,
            new_j_rot_flag: true,
            ..StarJobControls::default()
        });
        do_star_job_rotation_flags(&mut m, true);
        assert!(!m.controls.j_rot_flag, "initial change skipped on restart");
        do_star_job_rotation_flags(&mut m, false);
        assert!(m.controls.j_rot_flag);
        assert!(m.layout.i_j_rot.is_some());
    }
}
