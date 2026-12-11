// SPDX-License-Identifier: GPL-3.0-or-later
//! Johnson (`B, I, J, M, R, U, V`) filter transmission curves and
//! photometric zero-point fluxes (`data/colors_data/filters/Generic/Johnson`).
//!
//! The 7 standard Johnson broadband passbands that MESA ships, read from
//! the packaged MESA files, with their Vega (`vega_flam.csv`), AB
//! ($f_\nu = 3631\,$Jy) and ST
//! ($f_\lambda = 3.63 \times 10^{-9}\,\mathrm{erg\,s^{-1}\,cm^{-2}\,\AA^{-1}}$)
//! photon-counting zero-point fluxes.

use std::sync::LazyLock;

use crate::loader::atmosphere::parse_vega_text;
use crate::loader::filters_csv::parse_filter_text;
use crate::mesa_data::{embedded, JOHNSON_DIR, VEGA_FLAM};
use crate::photometry::{
    compute_ab_zero_point, compute_st_zero_point, compute_vega_zero_point,
};
use crate::types::{ColorsError, MagSystem};

/// Number of standard Johnson photometric filters (`B, I, J, M, R, U, V`).
pub const NUM_JOHNSON_FILTERS: usize = 7;

/// Number of output columns produced by `eval_colors` (`3 + 7 = 10`).
pub const NUM_COLORS_OUT: usize = 10;

/// Canonical history column names produced by `colors`
/// (`colors/private/colors_history.f90`).
pub const COLOR_COLUMN_NAMES: [&str; NUM_COLORS_OUT] = [
    "Mag_bol",
    "Flux_bol",
    "Interp_rad",
    "B",
    "I",
    "J",
    "M",
    "R",
    "U",
    "V",
];

/// Standard Johnson filter names in canonical MESA order.
pub const JOHNSON_FILTER_NAMES: [&str; NUM_JOHNSON_FILTERS] =
    ["B", "I", "J", "M", "R", "U", "V"];

/// Photometric filter transmission curve and precomputed zero-point fluxes.
///
/// Each passband is defined by its strictly increasing wavelength grid
/// (`wavelengths` in $\mathrm{\AA}$), dimensionless photon response
/// (`transmission`), and precomputed Vega, AB, and ST zero-point fluxes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FilterCurve {
    /// Filter passband identifier (e.g., `"B"`, `"V"`).
    pub name: &'static str,
    /// Wavelength grid in Angstroms (`AA`), strictly increasing.
    pub wavelengths: &'static [f64],
    /// Dimensionless filter transmission response $S_\lambda \in [0, 1]$.
    pub transmission: &'static [f64],
    /// Vega zero-point flux in $\mathrm{erg\,s^{-1}\,cm^{-2}\,\AA^{-1}}$.
    pub vega_zero_point: f64,
    /// AB zero-point flux in $\mathrm{erg\,s^{-1}\,cm^{-2}\,\AA^{-1}}$.
    pub ab_zero_point: f64,
    /// ST zero-point flux in $\mathrm{erg\,s^{-1}\,cm^{-2}\,\AA^{-1}}$.
    pub st_zero_point: f64,
}

impl FilterCurve {
    /// Returns the precomputed zero-point flux $F_0$ in
    /// $\mathrm{erg\,s^{-1}\,cm^{-2}\,\AA^{-1}}$ for [`MagSystem`] `sys`
    /// (`Vega`, `Ab`, or `St`) used in $m = -2.5 \log_{10}(F_{\mathrm{syn}} /
    /// F_0)$.
    #[inline]
    #[must_use]
    pub const fn zero_point(&self, sys: MagSystem) -> f64 {
        match sys {
            MagSystem::Vega => self.vega_zero_point,
            MagSystem::Ab => self.ab_zero_point,
            MagSystem::St => self.st_zero_point,
        }
    }
}

/// The Johnson `B, I, J, M, R, U, V` filters read from MESA `26.4.1`'s
/// `filters/Generic/Johnson` files packaged with the crate
/// ([`crate::mesa_data`]), in the order of the set's index file, with each
/// zero point computed as `colors_setup_tables` does
/// (`colors/public/colors_lib.f90:176-186`) against the packaged
/// `vega_flam.csv`.
///
/// # Panics
/// Panics only if the packaged MESA files fail to parse, which their pinned
/// SHA-256 digests rule out.
pub static JOHNSON_FILTERS: LazyLock<[FilterCurve; NUM_JOHNSON_FILTERS]> =
    LazyLock::new(|| {
        load_packaged_johnson().expect("packaged MESA Johnson filters parse")
    });

fn load_packaged_johnson(
) -> Result<[FilterCurve; NUM_JOHNSON_FILTERS], ColorsError> {
    let text = |rel: &str| -> Result<String, ColorsError> {
        let file = embedded(rel).ok_or_else(|| ColorsError::IoError {
            path: rel.to_string(),
            detail: String::from("not a packaged MESA file"),
        })?;
        String::from_utf8(file.bytes().into_owned()).map_err(|e| {
            ColorsError::IoError {
                path: rel.to_string(),
                detail: e.to_string(),
            }
        })
    };
    let vega = parse_vega_text(&text(VEGA_FLAM)?, VEGA_FLAM)?;
    let index = text(&format!("{JOHNSON_DIR}/Johnson"))?;
    let mut out = Vec::with_capacity(NUM_JOHNSON_FILTERS);
    for (rec, &name) in index.lines().zip(JOHNSON_FILTER_NAMES.iter()) {
        let fname = rec.trim_end();
        debug_assert_eq!(crate::utils::remove_dat(fname), name);
        let rel = format!("{JOHNSON_DIR}/{fname}");
        let (w, t) = parse_filter_text(&text(&rel)?, &rel)?;
        let vega_zero_point =
            compute_vega_zero_point(&vega.wavelengths, &vega.fluxes, &w, &t)?;
        let ab_zero_point = compute_ab_zero_point(&w, &t)?;
        let st_zero_point = compute_st_zero_point(&w, &t)?;
        out.push(FilterCurve {
            name,
            wavelengths: Box::leak(w.into_boxed_slice()),
            transmission: Box::leak(t.into_boxed_slice()),
            vega_zero_point,
            ab_zero_point,
            st_zero_point,
        });
    }
    out.try_into()
        .map_err(|v: Vec<FilterCurve>| ColorsError::InvalidData {
            context: "load_packaged_johnson",
            detail: format!(
            "Johnson index lists {} filters, expected {NUM_JOHNSON_FILTERS}",
            v.len()
        ),
        })
}
