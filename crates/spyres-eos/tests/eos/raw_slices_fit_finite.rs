// SPDX-License-Identifier: GPL-3.0-or-later
//! Every pinned raw 4-D EOS slice fits without a non-finite value (`#164`, `#1195`).
//!
//! [`EosDtXzTable::from_raw_bin`] applies upstream MESA's
//! `Check_XEoS_Interpolation_Data` (`eos/private/eosdt_load_tables.f90:409-426`)
//! post-fit zeroing (`DECISIONS #109`). This invariant check fits all `116`
//! pinned slices in the `eos_4d_raw` bundle *without* `Check_XEoS` masking
//! (and verifies all `CMS` vertices, which have no `Check_XEoS` pass) to prove
//! that no pinned table relies on zero-substitution for finite coefficients.

use std::path::PathBuf;

use spyres_eos::{CmsXTable, EosDtXzTable};
use spyres_utils::resolve_spyres_data_dir;

/// Number of raw slices in the `eos_4d_raw` bundle built from MESA `26.4.1`
/// (16 `eosDT`, 89 `FreeEOS`, 11 `CMS`).
const NUM_PINNED_RAW_SLICES: usize = 116;

#[test]
fn test_all_pinned_raw_eos_slices_fit_without_non_finite_entries() {
    let raw_dir = resolve_spyres_data_dir().join("eos_4d_raw");
    let mut paths: Vec<PathBuf> = std::fs::read_dir(&raw_dir)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", raw_dir.display()))
        .map(|entry| entry.expect("directory entry").path())
        .filter(|p| p.extension().is_some_and(|ext| ext == "raw"))
        .collect();
    paths.sort();
    assert_eq!(
        paths.len(),
        NUM_PINNED_RAW_SLICES,
        "unexpected number of raw slices in {}",
        raw_dir.display()
    );

    let mut failures = Vec::new();
    for path in &paths {
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .expect("utf-8 file name");
        let outcome = if name.starts_with("mesa-CMS_") {
            CmsXTable::from_raw_bin(path).and_then(|tbl| {
                let dense = tbl.dense.as_deref().unwrap_or(&[]);
                if dense
                    .iter()
                    .any(|v| v.coeffs.iter().any(|c| !c.is_finite()))
                {
                    Err(spyres_eos::EosError::InvalidState {
                        context: "raw_slices_fit_finite",
                        detail: format!(
                            "{name} produced non-finite CMS spline entries"
                        ),
                    })
                } else {
                    Ok(())
                }
            })
        } else {
            EosDtXzTable::check_raw_bin_fits_strictly(path)
        };
        if let Err(e) = outcome {
            failures.push(format!("{name}: {e}"));
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} raw slices failed to fit finitely:\n{}",
        failures.len(),
        paths.len(),
        failures.join("\n")
    );
}
