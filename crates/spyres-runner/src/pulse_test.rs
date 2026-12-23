// SPDX-License-Identifier: GPL-3.0-or-later
//! Standalone `gyre/test` and `adipls/test` suite drivers relocated out of
//! Layer 3 pulsation crates (`#1841`).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use spyres_adipls::adipls_setobs::{
    read_agsm_set_obs_icase6, FGONG_AMDL_STANDALONE_CGRAV,
};
use spyres_adipls::driver::run_adipls_program;
use spyres_adipls::model::{fgong_amdl_standalone, FgongModel};
use spyres_adipls::parser::prune_adipls_c_in;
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

/// RAII temporary scratch directory under `std::env::temp_dir()` removed on drop.
struct ScratchTempDir {
    path: PathBuf,
}

impl ScratchTempDir {
    fn new(prefix: &str) -> Result<Self, AdiplsError> {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "{prefix}_{}_{}",
            std::process::id(),
            id
        ));
        if path.exists() {
            let _ = std::fs::remove_dir_all(&path);
        }
        std::fs::create_dir_all(&path).map_err(|e| AdiplsError::Io {
            path: Some(path.display().to_string()),
            message: e.to_string(),
        })?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ScratchTempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Converts FGONG input to `amdl.mesa` in a fresh [`ScratchTempDir`] and prunes
/// `adipls.c.in` using `get-input` rules.
fn prepare_adipls_test_dir_from_fgong(
    fgong_raw: &str,
    adipls_in_raw: &str,
) -> Result<(ScratchTempDir, String), AdiplsError> {
    let fgong = FgongModel::from_fgong_str(fgong_raw)?;
    let amdl = fgong_amdl_standalone(FGONG_AMDL_STANDALONE_CGRAV, &fgong)?;
    let amdl_bytes = amdl.to_unformatted_bytes()?;
    let pruned_in = prune_adipls_c_in(adipls_in_raw);

    let tmp = ScratchTempDir::new("spyres_adipls_hex")?;
    let amdl_path = tmp.path().join("amdl.mesa");
    std::fs::write(&amdl_path, amdl_bytes).map_err(|e| AdiplsError::Io {
        path: Some(amdl_path.display().to_string()),
        message: e.to_string(),
    })?;
    Ok((tmp, pruned_in))
}

/// Reads `agsm.mesa` from `dir` and extracts flattened `(frq_uhz, ekin)`
/// values under `set-obs.d 16` (`icase0 = 6`).
fn read_adipls_test_dir_set_obs(dir: &Path) -> Result<Vec<f64>, AdiplsError> {
    let agsm_path = dir.join("agsm.mesa");
    let agsm_bytes =
        std::fs::read(&agsm_path).map_err(|e| AdiplsError::Io {
            path: Some(agsm_path.display().to_string()),
            message: e.to_string(),
        })?;
    let modes = read_agsm_set_obs_icase6(&agsm_bytes)?;
    let mut flat = Vec::with_capacity(modes.len() * 2);
    for m in modes {
        flat.push(m.frq_uhz);
        flat.push(m.ekin);
    }
    Ok(flat)
}
