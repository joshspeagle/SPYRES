// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired MESA `26.4.1` initialization helpers from `star/private/init_model.f90`
//! and `star/private/init.f90`.
//!
//! Covers the 3 previously unmapped routines across those two files:
//! - `get_revised_mass` (`star/private/init_model.f90:34-62`)
//! - `create_RSP2_model` (`star/private/init.f90:808-815`)
//! - `doing_restart` (`star/private/init.f90:1163-1166`)

use std::path::Path;

use spyres_autodiff::f_min_mesa;
use spyres_const::SECYER;

use crate::controls::StarError;
use crate::init::load_model::{finish_load_model, load_saved_mod};
use crate::init::relax_mass_comp::do_relax_mass;
use crate::inlist::runner::StarExtras;
use crate::state::model::StarModel;

/// Checks whether a photo/restart file exists on disk (`doing_restart`,
/// `star/private/init.f90:1163-1166`).
pub fn doing_restart(restart_filename: &Path) -> bool {
    restart_filename.exists()
}

/// Calls the `RSP2` model builder path (`create_RSP2_model`,
/// `star/private/init.f90:808-815`).
///
/// Upstream delegates to `model_builder(id, model_dir, do_create_RSP2_model,
/// .false., 'restart_photo', ierr)`. Because `restart` is unconditionally
/// `.false.`, `model_builder` (`star/private/init.f90:1026-1031`) ignores any
/// `restart_photo` file and always aborts with `mesa_error('need to add
/// build_rsp2_model')`.
///
/// # Errors
/// Always returns [`StarError::InvalidInput`] matching `init.f90:1028`.
pub fn create_rsp2_model(_case_dir: &Path) -> Result<(), StarError> {
    Err(StarError::InvalidInput(String::from(
        "need to add build_rsp2_model (star/private/init.f90:808-815, 1026-1031)",
    )))
}

/// Reads a saved model from `case_dir/model_fname`, validates that its
/// `initial_z` agrees with the requested `model.controls.initial_z` within
/// `1e-3`, relaxes the model mass to the requested
/// `model.controls.initial_mass` at `lg_max_abs_mdot = -3.5`, and caps
/// `dt_next <= 100 yr` (`get_revised_mass`, `star/private/init_model.f90:34-62`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if loading fails or `|loaded_z -
/// init_z| > 1e-3 * init_z`, or propagates errors from `finish_load_model`
/// or `do_relax_mass`.
pub fn get_revised_mass(
    model: &mut StarModel,
    case_dir: &Path,
    model_fname: &str,
    extras: &mut dyn StarExtras,
) -> Result<(), StarError> {
    const LG_MAX_ABS_MDOT: f64 = -3.5;

    let init_mass = model.controls.initial_mass;
    let init_z = model.controls.initial_z;

    let (dt, dt_next) = (model.dt, model.dt_next);
    let mut loaded = load_saved_mod(
        case_dir,
        model_fname,
        model.controls.get().clone(),
        model.job.get().clone(),
    )?;
    // `do_read_saved_model` sets `dt` and `dt_next` only from a
    // previous-model block (`star/private/read_model.f90:474-498`). The
    // reader returns `dt_next = -1` without one, the value `model_builder`
    // gives it (`star/private/init.f90:925`); called here directly, the star
    // keeps the values it had (`star/private/init_model.f90:48`).
    if loaded.dt_next < 0.0 {
        (loaded.dt, loaded.dt_next) = (dt, dt_next);
    }
    *model = loaded;

    if (model.controls.initial_z - init_z).abs() > 1.0e-3 * init_z {
        return Err(StarError::InvalidInput(format!(
            "saved model initial_z {} differs from requested {} by more than 1e-3 * init_z \
             (star/private/init_model.f90:51-54)",
            model.controls.initial_z, init_z
        )));
    }

    finish_load_model(model, extras)?;

    do_relax_mass(model, init_mass, LG_MAX_ABS_MDOT, extras)?;
    model.with_internal_controls_diff(
        "init_model:do_load_saved_model:initial_mass",
        "star/private/init_model.f90:57-60",
        |c| {
            c.initial_mass = init_mass;
        },
    );
    // Matches `init_model.o` `minsd 0x10(%rax)[dt_next], %xmm0[1d2*secyer]`
    // (`min(s% dt_next, 1d2*secyer)` at `star/private/init_model.f90:60`).
    model.dt_next = f_min_mesa(1.0e2 * SECYER, model.dt_next);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::{StarControls, StarJobControls};
    use crate::init::zams::load_zams_model;
    use crate::inlist::runner::DefaultStarExtras;

    #[test]
    fn doing_restart_and_create_rsp2_model_behave_per_upstream() {
        let missing = Path::new("/tmp/spyres_nonexistent_restart_photo_test");
        assert!(!doing_restart(missing));

        let dir = std::env::temp_dir()
            .join(format!("spyres_init_extra_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let photo = dir.join("restart_photo");
        let _ = std::fs::remove_file(&photo);

        let err = create_rsp2_model(&dir).unwrap_err();
        assert!(err.to_string().contains("need to add build_rsp2_model"));

        std::fs::write(&photo, b"dummy").expect("write temp restart file");
        assert!(doing_restart(&photo));
        // `create_RSP2_model` passes `restart = .false.` unconditionally, so
        // an existing `restart_photo` still reaches `need to add build_rsp2_model`.
        let restart_err = create_rsp2_model(&dir).unwrap_err();
        assert!(restart_err
            .to_string()
            .contains("need to add build_rsp2_model"));

        let _ = std::fs::remove_file(&photo);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn get_revised_mass_caps_dt_next_with_mesa_min_semantics() {
        let mut model = load_zams_model(
            StarControls {
                initial_mass: 1.0,
                initial_z: 0.02,
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("1 Msun ZAMS should load");
        model.dt_next = 1.0e12;

        let dir = std::env::temp_dir()
            .join(format!("spyres_revised_mass_cap_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let mod_path = dir.join("test_dt_cap.mod");
        let mod_text = crate::io::model_io::write_mod_string(&model)
            .expect("serialize .mod file");
        std::fs::write(&mod_path, mod_text).expect("write .mod file");

        let mut extras = DefaultStarExtras;
        get_revised_mass(&mut model, &dir, "test_dt_cap.mod", &mut extras)
            .expect("matching initial_z and mass succeeds");
        assert_eq!(model.controls.initial_mass.to_bits(), 1.0_f64.to_bits());
        assert_eq!(model.dt_next, 1.0e2 * SECYER);
        assert_eq!(
            f_min_mesa(1.0e2 * SECYER, f64::from_bits(0x7FF8_0000_0000_0000))
                .to_bits(),
            0x7FF8_0000_0000_0000
        );

        let _ = std::fs::remove_file(&mod_path);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn get_revised_mass_rejects_mismatched_initial_z() {
        let mut model = load_zams_model(
            StarControls {
                initial_mass: 1.0,
                initial_z: 0.02,
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .expect("1 Msun ZAMS should load");

        let dir = std::env::temp_dir()
            .join(format!("spyres_revised_mass_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let mod_path = dir.join("test_z_mismatch.mod");
        let mod_text = crate::io::model_io::write_mod_string(&model)
            .expect("serialize .mod file");
        std::fs::write(&mod_path, mod_text).expect("write .mod file");

        // Request an incompatible initial_z so `init_model.f90:51-54` rejects.
        model.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.initial_z = 0.01;
        }).unwrap();
        let mut extras = DefaultStarExtras;
        let err = get_revised_mass(
            &mut model,
            &dir,
            "test_z_mismatch.mod",
            &mut extras,
        )
        .unwrap_err();
        assert!(err.to_string().contains("initial_z"));

        let _ = std::fs::remove_file(&mod_path);
        let _ = std::fs::remove_dir(&dir);
    }
}
