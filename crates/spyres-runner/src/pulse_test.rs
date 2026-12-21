// SPDX-License-Identifier: GPL-3.0-or-later
//! Standalone `gyre/test` and `adipls/test` suite drivers relocated out of
//! Layer 3 pulsation crates (`#1841`).

use spyres_adipls::adipls_setobs::{
    prepare_adipls_test_dir_from_fgong, read_adipls_test_dir_set_obs,
};
use spyres_adipls::driver::run_adipls_program;
use spyres_adipls::AdiplsError;
use spyres_gyre::mesa::{parse_mesa_model_inputs, GyreMesa};
use spyres_gyre::GyreError;

/// Runs the upstream MESA `gyre/test` driver (`test_gyre.f90`) and returns all
/// `REAL(md%freq('UHZ'))` and `md%E_norm()` values in order.
///
/// # Errors
/// Propagates any namelist, model-parsing, or eigensolver [`GyreError`].
pub fn run_gyre_test_suite_values(
    gyre_in: &str,
    model_text: &str,
    gyre_dir: &str,
) -> Result<Vec<f64>, GyreError> {
    let mut gyre = GyreMesa::init(gyre_in)?;
    gyre.set_constant_str("GYRE_DIR", gyre_dir)?;

    let mut values = Vec::new();
    let collect = |gyre: &mut GyreMesa,
                   l: i32,
                   out: &mut Vec<f64>|
     -> Result<(), GyreError> {
        gyre.get_modes(l, &mut |md| {
            out.push(md.freq("UHZ")?.re);
            out.push(md.e_norm()?);
            Ok(0)
        })
    };

    gyre.read_model("model.dat", model_text)?;
    collect(&mut gyre, 0, &mut values)?;
    collect(&mut gyre, 1, &mut values)?;

    let (global_data, point_data, version) =
        parse_mesa_model_inputs(model_text)?;
    gyre.set_model(&global_data, &point_data, version)?;
    collect(&mut gyre, 0, &mut values)?;
    collect(&mut gyre, 1, &mut values)?;

    Ok(values)
}

/// Runs the standalone MESA `adipls/test` recipe (`fgong-amdl.d` ->
/// `get-input` -> `adipls.c.d` -> `set-obs.d 16`) in a temporary directory
/// and returns interleaved `(frq_uhz, ekin)` pairs.
///
/// # Errors
/// Propagates FGONG parsing, AMDL conversion, solver, or I/O errors.
pub fn run_adipls_test_suite_from_fgong(
    fgong_raw: &str,
    adipls_in_raw: &str,
) -> Result<Vec<f64>, AdiplsError> {
    let (tmp, pruned_in) =
        prepare_adipls_test_dir_from_fgong(fgong_raw, adipls_in_raw)?;
    let ierr = run_adipls_program(
        &pruned_in,
        tmp.path().to_path_buf(),
        Some("stdout.txt"),
    )?;
    if ierr != 0 && ierr != -1 {
        return Err(AdiplsError::Solver {
            routine: "run_adipls_program",
            message: format!("adipls exited with unexpected ierr={ierr}"),
        });
    }
    read_adipls_test_dir_set_obs(tmp.path())
}
