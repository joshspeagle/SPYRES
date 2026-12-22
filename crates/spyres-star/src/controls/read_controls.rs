// SPDX-License-Identifier: GPL-3.0-or-later
//! Mid-run re-reading of the `&controls` namelist (`star_read_controls`,
//! `star/public/star_lib.f90:663-669`; `read_controls`,
//! `star/private/ctrls_io.f90:616-631`).
//!
//! Upstream's namelist variables are module variables of `ctrls_io`. They
//! are set to their defaults once, before the run's inlists are read
//! (`ctrls_io.f90:600`), and keep the values of every later read.
//! `read_controls_file` reads a file's `&controls` group on top of them, and
//! `store_controls` then copies every namelist variable into the star
//! (`ctrls_io.f90:694`, `:767-2486`). A re-read therefore also returns any
//! control that code changed since the last read to its namelist value.
//!
//! `SPYRES` keeps the namelist variables as
//! [`StarModel::controls_namelist`] and stores them with the routines that
//! store the run's inlists, starting from [`StarControls::default`]. Some
//! fields of [`StarControls`] are not `&controls` namelist variables but
//! star state (the `&star_job` flags and what they set, per-step switches,
//! and the `&kap` and `&colors` values); `keep_star_state` carries those
//! over unchanged, as `store_controls` does not touch them.

use std::path::Path;

use crate::controls::{StarControls, StarError};
use crate::inlist::parser::{InlistBundle, SectionControls};
use crate::state::model::StarModel;

/// The `&controls` namelist variables as the last read left them, and
/// whether the run accepts unsupported controls (`#147`).
#[derive(Debug, Clone)]
pub struct ControlsNamelist {
    /// Every `&controls` assignment read so far, in order.
    pub section: SectionControls,
    /// The run's `allow_unsupported_controls`, applied to later reads too.
    pub allow_unsupported_controls: bool,
}

/// Reads the `&controls` group of `filename` in `case_dir` on top of the
/// model's namelist state and stores every namelist variable into
/// `model.controls` (`star_read_controls`,
/// `star/public/star_lib.f90:663-669`; `read_controls`,
/// `star/private/ctrls_io.f90:616-631`). `check_controls`'s test of
/// `energy_eqn_option` (`ctrls_io.f90:634-649`) is the option's parse in the
/// store. The model changes only when the read and the store succeed.
///
/// The two `&controls` variables `SPYRES` keeps in [`StarModel::job`],
/// `use_other_build_initial_model` and `pulse_data_format`, are stored
/// there.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when the model holds no namelist
/// state (it was not built from an inlist), when the file sets an unknown
/// or unsupported control (unless the run allows unsupported controls), or when a
/// namelist value or syntax fails to parse. File-open and include-depth errors
/// are discarded (`star/private/ctrls_io.f90:628-638`, `#1201`), leaving the
/// model unchanged (or re-storing existing namelist values when `filename` is
/// blank).
pub fn star_read_controls(
    model: &mut StarModel,
    case_dir: &Path,
    filename: &str,
) -> Result<(), StarError> {
    let Some(state) = model.controls_namelist.clone() else {
        return Err(StarError::InvalidInput(format!(
            "star_read_controls('{filename}'): the model holds no &controls \
             namelist state (it was not built from an inlist)"
        )));
    };
    let allow = state.allow_unsupported_controls;
    // Upstream `read_controls` skips opening when `filename` is blank
    // (`ctrls_io.f90:671`) and discards `read_controls_file`'s open `ierr`
    // inside `check_controls` (`ctrls_io.f90:628-638`, `#1201`), keeping the
    // old controls and namelist state when `filename` cannot be opened.
    let section = if filename.trim().is_empty() {
        state.section
    } else {
        match InlistBundle::read_controls_group_onto(
            case_dir,
            filename,
            state.section,
        ) {
            Ok(section) => section,
            Err(StarError::IoError(_)) => return Ok(()),
            Err(err) => return Err(err),
        }
    };
    let (mut controls, job) = InlistBundle::store_controls_from_namelist(
        case_dir, &section, &model.job, allow,
    )?;
    keep_star_state(&mut controls, &model.controls);
    model.with_internal_controls_diff(
        "ctrls_io:read_controls",
        "star/private/ctrls_io.f90:628-638",
        |c| *c = controls,
    );
    model.apply_star_job_job_diff("read_controls", |j| {
        j.use_other_build_initial_model = job.use_other_build_initial_model;
        j.pulse_data_format = job.pulse_data_format;
    });
    model.controls_namelist = Some(ControlsNamelist {
        section,
        allow_unsupported_controls: allow,
    });
    Ok(())
}

/// Copies from `current` into `stored` the fields of [`StarControls`] that
/// are not `&controls` namelist variables, which `store_controls` leaves
/// alone (`star/private/ctrls_io.f90:767-2486`).
pub(crate) fn keep_star_state(
    stored: &mut StarControls,
    current: &StarControls,
) {
    // None of these is a variable of `namelist /controls/`
    // (`star/private/ctrls_io.f90:35-553`), so `store_controls` does not set
    // them. Star variable flags (`star_data_step_input.inc:57-62,173,199`),
    // set by `&star_job` and the `set_*_flag` routines
    // (`star/private/set_flags.f90`).
    stored.v_flag = current.v_flag;
    stored.u_flag = current.u_flag;
    stored.rotation_flag = current.rotation_flag;
    stored.w_div_wc_flag = current.w_div_wc_flag;
    stored.d_omega_flag = current.d_omega_flag;
    stored.am_nu_rot_flag = current.am_nu_rot_flag;
    stored.rti_flag = current.rti_flag;
    stored.rsp_flag = current.rsp_flag;
    stored.rsp2_flag = current.rsp2_flag;
    // The `&star_job` RSP2 change controls (`populate_rsp_inlist`).
    stored.rsp2 = current.rsp2.clone();
    // Step state: `using_velocity_time_centering`
    // (`star_data_step_work.inc:895`; `init.f90:347`, `evolve.f90:389`),
    // `do_burn` and `do_mix` (`star_data_def.f90:66`;
    // `struct_burn_mix.f90:79-80`), `tau_factor`
    // (`star_data_step_input.inc:163`; `init.f90:342`,
    // `atm_support.f90:839`, `remove_shells.f90:1133`) and
    // `need_to_set_history_names_etc` (`star_data_step_input.inc:143`;
    // `init.f90:583`, `history.f90:149`).
    stored.using_velocity_time_centering =
        current.using_velocity_time_centering;
    stored.do_burn = current.do_burn;
    stored.do_mix = current.do_mix;
    stored.tau_factor = current.tau_factor;
    stored.output.need_to_set_history_names_etc =
        current.output.need_to_set_history_names_etc;
    // `SPYRES` fields with no upstream star variable behind them.
    stored.use_other_overshooting_scheme =
        current.use_other_overshooting_scheme;
    stored.ts_stop.check_mass_sum_for_infall =
        current.ts_stop.check_mass_sum_for_infall;
    // `Zbase` is a `&kap` variable (`kap/private/kap_ctrls_io.f90:31`) and
    // the `&colors` namelist is not read by `read_controls`.
    stored.zbase = current.zbase;
    stored.colors = current.colors.clone();
}
