// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust extraction of `set-obs.d` (`icasin = 16` -> `icase0 = 6`,
//! `rdfreq.d.f:213-228`) mode observables from ADIPLS grand-summary
//! (`agsm.mesa`) records, and standalone FGONG-to-`set-obs` test driver
//! (`#171`).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::driver::run_adipls_program;
use crate::error::AdiplsError;
use crate::model::{fgong_amdl_standalone, FgongModel};
use crate::parser::prune_adipls_c_in;
use spyres_utils::fortran_unformatted::RecordReader;

/// Gravitational constant hard-coded in standalone `fgong-amdl.d.f:101`
/// (`cgrav = 6.67232d-8`).
pub const FGONG_AMDL_STANDALONE_CGRAV: f64 = 6.672_32e-8_f64;

/// Number of 8-byte words in a grand-summary (`agsm`) record (`cs(1:50)`).
const AGSM_CS_LEN: usize = 50;

/// Scale factor converting dimensionless frequency ratio to $\mu\mathrm{Hz}$ in
/// `rdfreq.d.f:219` (`16666.6666667d0 / cs(25)`).
const RDFREQ_UHZ_SCALE: f64 = 16_666.666_666_7_f64;

/// One mode line produced by `set-obs.d` (`icase0 = 6`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SetObsMode {
    /// Spherical harmonic degree `l` (`nint(cs(18))`).
    pub l: i32,
    /// Radial order `nord` (`nint(cs(19))`).
    pub nord: i32,
    /// Cyclic eigenfrequency $\nu$ ($\mu\mathrm{Hz}$, `frq`).
    pub frq_uhz: f64,
    /// Dimensionless normalized mode inertia `ekin` (`cs(24)`).
    pub ekin: f64,
}

/// Extract `(l, nord, frq, ekin)` rows from an unformatted `agsm.mesa` file
/// using `set-obs.d 16` (`icase0 = 6`, `icase2 = 0`, `set-obs.d.f:122-137`,
/// `rdfreq.d.f:213-228`).
///
/// Skips `x`-records where `cs(2) <= 1.0`, and when rotational splitting is
/// active (`icase = ics(5)`, `irotsl = mod(icase/100, 10) == 1`) skips
/// non-zonal modes (`cs(38) != 0`). For retained mode records, sets
/// `sig = cs(21)` (falling back to `cs(20)` if `sig <= 0.0`), computes
/// `frq = sqrt(sig / cs(20)) * 16666.6666667d0 / cs(25)`, and reads
/// `ekin = cs(24)`.
///
/// # Errors
/// Returns [`AdiplsError::InvalidModel`] if an unformatted record is corrupt
/// or lacks 50 words, or [`AdiplsError::ConversionOverflow`] if `cs(18..19)`
/// do not fit `i32`.
pub fn read_agsm_set_obs_icase6(
    agsm_bytes: &[u8],
) -> Result<Vec<SetObsMode>, AdiplsError> {
    let mut reader = RecordReader::new(agsm_bytes);
    let mut modes = Vec::new();
    while !reader.at_end() {
        reader
            .next_record()
            .map_err(|message| AdiplsError::InvalidModel { message })?;
        let cs = reader
            .reals(AGSM_CS_LEN)
            .map_err(|message| AdiplsError::InvalidModel { message })?;
        // `rdfreq.d.f`: skip model x-records (`cs(2) <= 1.d0`).
        if cs[1] <= 1.0_f64 {
            continue;
        }
        // `set-obs.d.f:21,122-137`: `equivalence(cs(39), ics(1))` places
        // `icase = ics(5)` in the low 32 bits of `cs(41)` (`cs[40]`). With
        // `icasin = 16` (`icase2 = 0`), skip non-zonal (`cs(38) != 0`) modes
        // whenever rotational splitting is active (`irotsl == 1`).
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let icase = (cs[40].to_bits() & 0xffff_ffff) as u32 as i32;
        let irotsl = (icase / 100) % 10;
        if irotsl == 1 && cs[37] != 0.0_f64 {
            continue;
        }
        let l_f = cs[17].round();
        let nord_f = cs[18].round();
        if !l_f.is_finite()
            || l_f < f64::from(i32::MIN)
            || l_f > f64::from(i32::MAX)
        {
            return Err(AdiplsError::ConversionOverflow {
                field: "cs(18)",
                value: cs[17],
            });
        }
        if !nord_f.is_finite()
            || nord_f < f64::from(i32::MIN)
            || nord_f > f64::from(i32::MAX)
        {
            return Err(AdiplsError::ConversionOverflow {
                field: "cs(19)",
                value: cs[18],
            });
        }
        #[allow(clippy::cast_possible_truncation)]
        let l = l_f as i32;
        #[allow(clippy::cast_possible_truncation)]
        let nord = nord_f as i32;
        let sig = if cs[20] > 0.0_f64 { cs[20] } else { cs[19] };
        let frq_uhz = (sig / cs[19]).sqrt() * RDFREQ_UHZ_SCALE / cs[24];
        let ekin = cs[23];
        modes.push(SetObsMode {
            l,
            nord,
            frq_uhz,
            ekin,
        });
    }
    Ok(modes)
}

/// RAII temporary scratch directory under `std::env::temp_dir()` removed on drop.
pub struct ScratchTempDir {
    path: PathBuf,
}

impl ScratchTempDir {
    /// Creates an empty temporary directory under `std::env::temp_dir()`.
    ///
    /// # Errors
    /// Returns [`AdiplsError::Io`] if directory creation fails.
    pub fn new(prefix: &str) -> Result<Self, AdiplsError> {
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

    /// Returns the path to the temporary directory.
    #[must_use]
    pub fn path(&self) -> &Path {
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
///
/// # Errors
/// Propagates FGONG parsing, AMDL conversion, or filesystem I/O errors.
pub fn prepare_adipls_test_dir_from_fgong(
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
///
/// # Errors
/// Propagates I/O or `agsm.mesa` parsing errors.
pub fn read_adipls_test_dir_set_obs(
    dir: &Path,
) -> Result<Vec<f64>, AdiplsError> {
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

/// Run the full standalone MESA `adipls/test` recipe (`fgong-amdl.d` ->
/// `get-input` -> `adipls.c.d` -> `set-obs.d 16`) in a temporary directory
/// under `std::env::temp_dir()` (cleaned on drop) and return interleaved
/// `(frq_uhz, ekin)` pairs matching `adipls/exact_tested_values.tsv`.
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

#[cfg(test)]
mod tests {
    use super::*;

    fn agsm_record(icase: u32, cs38_em: f64, cs21_sig: f64) -> Vec<u8> {
        let mut cs = [0.0_f64; AGSM_CS_LEN];
        cs[1] = 2.0_f64;
        cs[17] = 1.0_f64;
        cs[18] = 2.0_f64;
        cs[19] = 1.0_f64;
        cs[20] = cs21_sig;
        cs[23] = 0.25_f64;
        cs[24] = 1.0_f64;
        cs[37] = cs38_em;
        cs[40] = f64::from_bits(u64::from(icase));
        let mut bytes = Vec::with_capacity(4 + AGSM_CS_LEN * 8 + 4);
        let rec_len = u32::try_from(AGSM_CS_LEN * 8).expect("agsm byte len");
        bytes.extend_from_slice(&rec_len.to_le_bytes());
        for word in cs {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        bytes.extend_from_slice(&rec_len.to_le_bytes());
        bytes
    }

    #[test]
    fn read_agsm_set_obs_icase6_filters_non_zonal_when_irotsl_one() {
        let mut bytes = Vec::new();
        // irotsl == 0 (icase = 10) with cs(38) != 0: kept.
        bytes.extend_from_slice(&agsm_record(10, 1.0_f64, 4.0_f64));
        // irotsl == 1 (icase = 110) with cs(38) == 0: kept.
        bytes.extend_from_slice(&agsm_record(110, 0.0_f64, 9.0_f64));
        // irotsl == 1 (icase = 110) with cs(38) = +1 / -1: skipped.
        bytes.extend_from_slice(&agsm_record(110, 1.0_f64, 16.0_f64));
        bytes.extend_from_slice(&agsm_record(110, -1.0_f64, 25.0_f64));

        let modes = read_agsm_set_obs_icase6(&bytes).expect("parse agsm");
        assert_eq!(modes.len(), 2);
        assert_eq!(
            modes[0].frq_uhz.to_bits(),
            (2.0_f64 * RDFREQ_UHZ_SCALE).to_bits()
        );
        assert_eq!(
            modes[1].frq_uhz.to_bits(),
            (3.0_f64 * RDFREQ_UHZ_SCALE).to_bits()
        );
    }
}
