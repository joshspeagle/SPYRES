// SPDX-License-Identifier: GPL-3.0-or-later
//! Photo restart: `load_restart_photo` and the `restart` branch of
//! `model_builder` (`star/private/init.f90:839-846, 899-911`).

use spyres_const::SECYER;

use crate::controls::{StarControls, StarError, StarJobControls};
use crate::inlist::parser::InlistBundle;
use crate::inlist::runner::StarExtras;
use crate::state::model::StarModel;

/// The `restart_filename` of `run1_star` (`star/job/run_star_support.f90:
/// 98`): a restart is taken when this file exists in the run directory
/// (`doing_a_restart`, `star/public/star_lib.f90:467-471`).
pub const RESTART_PHOTO_NAME: &str = "restart_photo";

/// `load_restart_photo(id, restart_filename, ierr)` and the first half of
/// `model_builder`'s `restart` branch (`star/private/init.f90:839-846,
/// 884-905`): reads the photo into a star with the run's `controls` (whose
/// `initial_y` default is already applied, `init.f90:891`) and `job`,
/// checks the initial values, and defines the photo's net.
///
/// The star's EOS and opacity settings are the run's, as upstream's star
/// has them before the photo is read. [`finish_restart`] completes the
/// branch once the caller has installed the run's hooks.
///
/// # Errors
/// The errors of [`crate::io::photo_mesa_in::read_star_photo`] and of
/// `set_net`.
pub(crate) fn load_restart_photo(
    bundle: &InlistBundle,
    controls: StarControls,
    job: StarJobControls,
    restart_filename: &str,
) -> Result<StarModel, StarError> {
    // `initial_mass = s% initial_mass; initial_z = s% initial_z`
    // (`init.f90:888-889`), the inlist values.
    let (initial_mass, initial_z) = (controls.initial_mass, controls.initial_z);
    let path = bundle.case_dir.join(restart_filename);
    let (mut m, ctx) = crate::io::photo_mesa_in::read_star_photo(
        controls,
        job,
        restart_filename,
        &path,
        Some(&bundle.case_dir),
    )?;
    // `s% doing_first_model_of_run = .false.` (`init.f90:900`);
    // `doing_first_model_after_restart` (`:901`) is read nowhere in `star`.
    m.doing_first_model_of_run = false;
    m.aux.restart_photo = Some(ctx);
    super::job_init::check_initials(initial_mass, initial_z, &m);
    m.eos_config = bundle.eos_config;
    m.kap_config = bundle.kap_config.clone();
    let net_name = m.job.net_name.clone();
    crate::micro::micro::set_net(&mut m, &net_name, Some(&bundle.case_dir))?;
    // `if (s% rotation_flag) s% have_j_rot = .true.` (`init.f90:906`).
    if m.controls.rotation_flag {
        m.aux.have_j_rot = true;
    }
    Ok(m)
}

/// The rest of `model_builder`'s `restart` branch
/// (`star/private/init.f90:907-911`): `finish_load_model(s, .true., ierr)`
/// and the `max_years_for_timestep` cap on `dt_next`.
///
/// `init_def` (`:907`) sets the `RSP` module constants, which `SPYRES`
/// derives from the controls where they are used. An `RSP` star finishes
/// through `rsp_setup_model` with `restart`. Before
/// `finish_load_model` the star's EOS state and start values are filled as
/// for a `.mod` load (`finish_init_model`); `generations` stays at the `0`
/// of `alloc_star_data` (`init.f90:514`), which only a built or `.mod`
/// model sets to `1` (`init.f90:965-1033`, `read_model.f90:438, 463`).
///
/// # Errors
/// The errors of `finish_load_model`.
pub fn finish_restart(
    model: &mut StarModel,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    if let Some(ctx) = model.aux.restart_photo.as_ref() {
        if ctx.has_non_default_xtra() && !extras.supports_photo_xtra() {
            return Err(StarError::InvalidInput(String::from(
                "finish_restart: photo holds extra_iwork, extra_work, \
                 ixtra, xtra or lxtra words (star/private/photo_in.f90:198-240) \
                 and extras does not opt into supports_photo_xtra",
            )));
        }
    }
    let other_records = model
        .aux
        .restart_photo
        .as_ref()
        .map(|ctx| ctx.other_photo_records.clone());
    if let Some(records) = other_records {
        extras.other_photo_read(model, &records)?;
    }
    let dq = model.dq.clone();
    if model.controls.rsp_flag {
        // The mesh and basic variables of an `RSP` `.mod` load
        // (`read_mod_str_with_dir`), then `finish_load_model`'s `RSP`
        // set-up with `restart` (`star/private/read_model.f90:150-181`,
        // `star/private/rsp.f90:247-250, 306-309`), which also applies the
        // `max_years_for_timestep` cap (`init.f90:909-910`).
        model.set_qs()?;
        model.set_xqs();
        model.set_m_and_dm();
        model.pack_xh();
        model.set_m_grav_and_grav()?;
        model.try_unpack_xh()?;
        crate::micro::micro::set_basic_vars(model)?;
        model.save_start_values()?;
        model.save_old_values();
        model.dq = dq;
        model.generations = 0;
        crate::inlist::runner::install_star_aux_hooks(&*extras, model);
        return crate::rsp::driver::rsp_setup_model(model, false, true);
    }
    model.finish_init_model()?;
    model.dq = dq;
    model.generations = 0;
    super::load_model::finish_load_model_for(model, true, extras)?;
    if model.controls.max_years_for_timestep > 0.0 {
        // `s% dt_next = min(s% dt_next, secyer*s% max_years_for_timestep)`
        // (`init.f90:909-910`).
        model.dt_next = spyres_math::f_min_mesa(
            model.dt_next,
            SECYER * model.controls.max_years_for_timestep,
        );
    }
    Ok(())
}

/// The restart photo `start_run1_star` looks for: `restart_filename`
/// itself when it is `'restart_photo'`, otherwise the file of that name in
/// `photo_directory` (`star/job/run_star_support.f90:433-436`; the
/// comparison ignores trailing blanks, as Fortran's does).
#[must_use]
pub(crate) fn restart_file_name(
    restart_filename: &str,
    photo_directory: &str,
) -> String {
    let name = restart_filename.trim_end();
    if name == RESTART_PHOTO_NAME {
        name.to_owned()
    } else {
        format!("{}/{name}", photo_directory.trim_end())
    }
}
