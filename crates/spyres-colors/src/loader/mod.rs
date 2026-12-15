// SPDX-License-Identifier: GPL-3.0-or-later
//! Runtime path resolution, table/filter/Vega loaders, CSV SED writer, and
//! dynamic multi-filter photometry context (`colors_lib.f90`,
//! `colors_utils.f90`, `colors_history.f90`, `synthetic.f90`).

pub use crate::photometry::calculate_bolometric_phot;

pub(crate) mod atmosphere;
pub mod file_stencil;
pub(crate) mod filters_csv;
mod list_read;
mod source;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::photometry::{
    calculate_bolometric_phot_mut, calculate_synthetic_flux, convolve_at,
    mesa_neg_2p5_log10,
};
use crate::sed_cube::SedCube;
use crate::types::{ColorsError, MagSystem};
use crate::utils::{
    compute_interp_radius_lookup, interpolate_array, simpson_integration_fn,
};

use atmosphere::{load_stellar_atmosphere, load_vega};
pub use atmosphere::{
    load_lookup_table_entries, load_sed_file, load_vega_file, LookupRow,
    VegaSpectrum,
};
pub use file_stencil::{get_closest_stellar_models, SedFileGrid};
pub use filters_csv::load_filter_file;
use filters_csv::{
    load_instrument_filters, read_instrument_filter_names, write_sed_csv,
};
use source::ColorsFs;

/// Returns the number of `colors` history columns (`3 + num_color_filters`, or
/// `0` when `use_colors` is `false`) by reading only the instrument filter index
/// without loading Vega spectra, filter curves, or SED cubes
/// (`colors/private/colors_history.f90:33-53`, `#1157`).
///
/// # Errors
/// Returns [`ColorsError`] if `use_colors` is `true` and the instrument
/// directory or filter index cannot be resolved.
pub fn how_many_colors_history_columns(
    use_colors: bool,
    instrument: &str,
    mesa_dir: &str,
    case_dir: Option<&Path>,
) -> Result<usize, ColorsError> {
    if !use_colors {
        return Ok(0);
    }
    let names = read_instrument_filter_names(
        instrument,
        ColorsFs { mesa_dir, case_dir },
    )?;
    Ok(3 + names.len())
}

/// Returns the ordered `colors` history column names (`["Mag_bol", "Flux_bol",
/// "Interp_rad", <filter stems...>]`) without loading SED cubes or Vega files.
///
/// # Errors
/// Returns [`ColorsError`] if `use_colors` is `true` and the instrument index
/// cannot be read.
pub fn colors_history_column_names(
    use_colors: bool,
    instrument: &str,
    mesa_dir: &str,
    case_dir: Option<&Path>,
) -> Result<Vec<String>, ColorsError> {
    if !use_colors {
        return Ok(Vec::new());
    }
    let mut names = vec![
        String::from("Mag_bol"),
        String::from("Flux_bol"),
        String::from("Interp_rad"),
    ];
    names.extend(read_instrument_filter_names(
        instrument,
        ColorsFs { mesa_dir, case_dir },
    )?);
    Ok(names)
}

/// Single photometric filter loaded from disk or built-in Johnson tables.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedFilter {
    /// Original filename from the instrument index (e.g., `"G.dat"`).
    pub raw_filename: String,
    /// Stripped filter identifier used as the history column header (e.g., `"G"`).
    pub name: String,
    /// Strictly increasing filter wavelength grid in Angstroms ($\mathrm{\AA}$).
    pub wavelengths: Vec<f64>,
    /// Dimensionless filter transmission response $S_\lambda$.
    pub transmission: Vec<f64>,
    /// Precomputed Vega zero-point flux ($\mathrm{erg\,s^{-1}\,cm^{-2}\,\AA^{-1}}$).
    pub vega_zero_point: f64,
    /// Precomputed AB zero-point flux ($\mathrm{erg\,s^{-1}\,cm^{-2}\,\AA^{-1}}$).
    pub ab_zero_point: f64,
    /// Precomputed ST zero-point flux ($\mathrm{erg\,s^{-1}\,cm^{-2}\,\AA^{-1}}$).
    pub st_zero_point: f64,
}

impl LoadedFilter {
    /// Returns the precomputed zero-point flux for magnitude system `sys`.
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

/// Output produced by evaluating `colors` history columns for one stellar state.
#[derive(Debug, Clone, PartialEq)]
pub struct ColorsEvalOutput {
    /// Bolometric magnitude $m_{\mathrm{bol}}$ (`Mag_bol`).
    pub mag_bol: f64,
    /// Bolometric flux $F_{\mathrm{bol}}$ in $\mathrm{erg\,s^{-1}\,cm^{-2}}$ (`Flux_bol`).
    pub flux_bol: f64,
    /// Normalized nearest-grid distance (`Interp_rad`).
    pub interp_rad: f64,
    /// Synthetic passband magnitudes ordered identically to `filters`.
    pub filter_mags: Vec<f64>,
}

/// Loaded stellar atmosphere cube, filter passbands, zero-points, and runtime
/// output settings for `&colors` history evaluation.
#[derive(Debug, Clone)]
pub struct ColorsContext {
    /// Loaded atmosphere SED cube.
    pub cube: Arc<SedCube>,
    /// Lookup-table `teff` values (`colors/public/colors_def.f90:64`).
    pub lu_teff: Vec<f64>,
    /// Lookup-table `logg` values (`colors/public/colors_def.f90:62`).
    pub lu_logg: Vec<f64>,
    /// Lookup-table metallicity values (`colors/public/colors_def.f90:63`).
    pub lu_meta: Vec<f64>,
    /// Minimum metallicity `[M/H]` from `lookup_table.csv` (`minval(lu_meta)`).
    pub lu_meta_min: f64,
    /// Maximum metallicity `[M/H]` from `lookup_table.csv` (`maxval(lu_meta)`).
    pub lu_meta_max: f64,
    /// Loaded photometric filters in canonical instrument order.
    pub filters: Vec<LoadedFilter>,
    /// Filter transmissions resampled onto `cube.wavelengths`.
    filters_on_sed_grid: Vec<Vec<f64>>,
    /// Denominator integrals $\int S_\lambda \lambda\,d\lambda$ on `cube.wavelengths`.
    filter_norm_integrals: Vec<f64>,
    /// Magnitude system selected by `mag_system`
    /// ([`MagSystem::from_upstream`]); `None` for a name upstream does not
    /// recognise, which gives every filter a zero point of `-1`.
    pub mag_system: Option<MagSystem>,
    /// Observer distance $d$ in $\mathrm{cm}$.
    pub distance: f64,
    /// Reference solar $(Z/X)_\odot$ ratio for $[\mathrm{M/H}]$ mapping.
    pub z_over_x_ref: f64,
    /// Whether to write per-filter SED CSV files (`make_csv`).
    pub make_csv: bool,
    /// Whether `make_csv` includes `_<model_number:08>` per-step suffixes.
    pub sed_per_model: bool,
    /// Directory where `make_csv` writes CSV files.
    pub results_dir: PathBuf,
    /// `instrument` as configured, compared by `PartialEq`.
    pub instrument_key: String,
    /// `stellar_atm` as configured.
    pub stellar_atm_key: String,
    /// `vega_sed` as configured.
    pub vega_sed_key: String,
    /// `mesa_dir` the paths were resolved against.
    pub mesa_dir: String,
}

impl PartialEq for ColorsContext {
    fn eq(&self, other: &Self) -> bool {
        self.instrument_key == other.instrument_key
            && self.stellar_atm_key == other.stellar_atm_key
            && self.vega_sed_key == other.vega_sed_key
            && self.mesa_dir == other.mesa_dir
            && self.mag_system == other.mag_system
            && self.distance.to_bits() == other.distance.to_bits()
            && self.z_over_x_ref.to_bits() == other.z_over_x_ref.to_bits()
            && self.make_csv == other.make_csv
            && self.sed_per_model == other.sed_per_model
            && self.results_dir == other.results_dir
            && self.filters.len() == other.filters.len()
            && self
                .filters
                .iter()
                .zip(&other.filters)
                .all(|(a, b)| a.name == b.name)
    }
}

impl Eq for ColorsContext {}

/// Options specifying `&colors` controls needed to load a [`ColorsContext`].
#[derive(Debug, Clone, PartialEq)]
pub struct ColorsLoadConfig<'a> {
    /// Filter directory / instrument index (`instrument`).
    pub instrument: &'a str,
    /// Stellar atmosphere SED grid directory (`stellar_atm`).
    pub stellar_atm: &'a str,
    /// Vega reference spectrum path (`vega_sed`).
    pub vega_sed: &'a str,
    /// Magnitude system identifier (`mag_system`: `"Vega"`, `"AB"`, `"ST"`).
    pub mag_system: &'a str,
    /// Observer distance in $\mathrm{cm}$ (`distance`).
    pub distance: f64,
    /// Solar metal-to-hydrogen reference ratio (`z_over_x_ref`).
    pub z_over_x_ref: f64,
    /// Whether to write SED CSV files (`make_csv`).
    pub make_csv: bool,
    /// Whether CSV filenames include model numbers (`sed_per_model`).
    pub sed_per_model: bool,
    /// Output directory for SED CSV files (`colors_results_directory`).
    pub colors_results_directory: &'a str,
    /// MESA root that `colors` paths resolve against (`mesa_dir` of
    /// `const/public/const_def.f90:186-198`).
    pub mesa_dir: &'a str,
}

impl ColorsContext {
    /// `colors_setup_tables` (`colors/public/colors_lib.f90:127-198`): loads
    /// the filter list, atmosphere grid, Vega SED and filter curves named by
    /// the `&colors` controls, with paths resolved as upstream's
    /// `resolve_path` does (`colors_utils.f90:493-525`) against
    /// `cfg.mesa_dir`, relative paths being relative to `case_dir` (the
    /// directory MESA runs in). A file missing on disk is read from the MESA
    /// `26.4.1` copy packaged with SPYRES when the resolved path is exactly
    /// that file's path under `mesa_dir` ([`crate::mesa_data`]).
    ///
    /// # Errors
    /// Returns [`ColorsError`] if a file it needs is missing (on disk and
    /// among the packaged MESA files) or malformed, as upstream's loaders
    /// stop with `mesa_error`.
    pub fn load(
        cfg: &ColorsLoadConfig<'_>,
        case_dir: Option<&Path>,
    ) -> Result<Self, ColorsError> {
        // `colors_setup_tables` (`colors/public/colors_lib.f90:127-198`)
        // checks none of the controls: an unknown `mag_system` gives a zero
        // point of `-1` when the columns are evaluated
        // (`colors_history.f90:126-127`), and `distance` and
        // `z_over_x_ref` are used as given.
        let mag_system = MagSystem::from_upstream(cfg.mag_system);

        let fs_ctx = ColorsFs {
            mesa_dir: cfg.mesa_dir,
            case_dir,
        };
        let atm = load_stellar_atmosphere(cfg.stellar_atm, fs_ctx)?;
        let cube = atm.cube;

        let vega = load_vega(cfg.vega_sed, fs_ctx)?;
        let filters = load_instrument_filters(cfg.instrument, &vega, fs_ctx)?;

        let mut filters_on_sed_grid = Vec::with_capacity(filters.len());
        let mut filter_norm_integrals = Vec::with_capacity(filters.len());
        for filt in &filters {
            let f_interp = interpolate_array(
                &filt.wavelengths,
                &filt.transmission,
                &cube.wavelengths,
            )?;
            let norm = simpson_integration_fn(
                &cube.wavelengths,
                f_interp.len(),
                // `filter_on_sed_grid*wavelengths` (`synthetic.o:0x1e80-
                // 0x1ed9`: wavelength as destination, #1606).
                |i| spyres_math::f_mul_mesa(cube.wavelengths[i], f_interp[i]),
            )?;
            // A norm that is not positive is handled where it is used, as
            // in `calculate_synthetic_flux` (`synthetic.f90:135-140`).
            filters_on_sed_grid.push(f_interp);
            filter_norm_integrals.push(norm);
        }

        // CSV files are written to `trim(colors_results_directory)//'/'//
        // <name>` (`synthetic.f90:73-80`), so a blank directory names files
        // at the filesystem root.
        let raw_dir = cfg.colors_results_directory.trim_end_matches(' ');
        let rel_dir = if raw_dir.is_empty() { "/" } else { raw_dir };
        let results_dir = match case_dir {
            Some(base) if Path::new(rel_dir).is_relative() => {
                base.join(rel_dir)
            }
            _ => PathBuf::from(rel_dir),
        };

        Ok(Self {
            cube,
            lu_teff: atm.lu_teff,
            lu_logg: atm.lu_logg,
            lu_meta: atm.lu_meta,
            lu_meta_min: atm.lu_meta_min,
            lu_meta_max: atm.lu_meta_max,
            filters,
            filters_on_sed_grid,
            filter_norm_integrals,
            mag_system,
            distance: cfg.distance,
            z_over_x_ref: cfg.z_over_x_ref,
            make_csv: cfg.make_csv,
            sed_per_model: cfg.sed_per_model,
            results_dir,
            instrument_key: cfg.instrument.to_string(),
            stellar_atm_key: cfg.stellar_atm.to_string(),
            vega_sed_key: cfg.vega_sed.to_string(),
            mesa_dir: cfg.mesa_dir.to_string(),
        })
    }

    /// Returns the ordered output history column names:
    /// `["Mag_bol", "Flux_bol", "Interp_rad", <filter_1>, ...]`
    /// (`colors_history.f90:102-113`).
    #[must_use]
    pub fn column_names(&self) -> Vec<String> {
        let mut names = Vec::with_capacity(3 + self.filters.len());
        names.push(String::from("Mag_bol"));
        names.push(String::from("Flux_bol"));
        names.push(String::from("Interp_rad"));
        for f in &self.filters {
            names.push(f.name.clone());
        }
        names
    }

    /// Evaluates bolometric photometry, `Interp_rad`, and all configured
    /// synthetic passbands at surface state `(t_eff, log_g, r_cm)` and
    /// photospheric composition `(phot_x, phot_z)`, optionally writing per-filter
    /// SED CSV files (`colors_history.f90`, `history.f90:272-293`,
    /// `synthetic.f90:68-122`).
    ///
    /// # Errors
    /// Returns [`ColorsError`] if Simpson quadrature or CSV writing fails.
    pub fn eval_and_maybe_write_csv(
        &self,
        t_eff: f64,
        log_g: f64,
        phot_x: f64,
        phot_z: f64,
        r_cm: f64,
        model_number: usize,
        write_csv: bool,
    ) -> Result<ColorsEvalOutput, ColorsError> {
        let m_div_h = if phot_x > 0.0 && phot_z > 0.0 {
            let raw = spyres_math::log10((phot_z / phot_x) / self.z_over_x_ref);
            clamp_m_div_h(raw, self.lu_meta_min, self.lu_meta_max)
        } else {
            self.lu_meta_min
        };

        let interp_rad = compute_interp_radius_lookup(
            t_eff,
            log_g,
            m_div_h,
            &self.lu_teff,
            &self.lu_logg,
            &self.lu_meta,
        )?;
        let _ = interp_rad;
        self.data_for_colors_history_columns(
            t_eff,
            log_g,
            m_div_h,
            r_cm,
            model_number,
            write_csv,
        )
    }

    /// Direct MESA `colors_history.f90:55-155` evaluator taking metallicity
    /// `[M/H]` explicitly (without abundance clamp or `phot_x/phot_z` logging).
    ///
    /// Returns [`ColorsError::HistoryEvalFailed`] (carrying populated
    /// `Mag_bol`, `Flux_bol`, `Interp_rad`, and `-1.0` sentinel filter mags)
    /// when `!(t_eff >= 0.0)` or any CSV write fails (`colors_history.f90:140-144`,
    /// `#1156`).
    ///
    /// # Errors
    /// Returns [`ColorsError`] on invalid array lengths, negative/NaN `t_eff`,
    /// or CSV filesystem I/O failure.
    pub fn data_for_colors_history_columns(
        &self,
        t_eff: f64,
        log_g: f64,
        metallicity: f64,
        r_cm: f64,
        model_number: usize,
        write_csv: bool,
    ) -> Result<ColorsEvalOutput, ColorsError> {
        let interp_rad = compute_interp_radius_lookup(
            t_eff,
            log_g,
            metallicity,
            &self.lu_teff,
            &self.lu_logg,
            &self.lu_meta,
        )?;
        let mut cleaned = self.cube.eval_sed_hermite_generic(
            t_eff,
            log_g,
            metallicity,
            r_cm,
            self.distance,
        );
        let w = &self.cube.wavelengths;
        let n = w.len();
        if cleaned.len() != n || n < 2 {
            return Err(ColorsError::InvalidArrayLength {
                context: "ColorsContext::data_for_colors_history_columns",
                got: cleaned.len(),
                expected: n.max(2),
            });
        }

        // Match `bolometric.f90:75-98`: clean negative / non-positive-wave
        // entries in `0..n-1` in-place before bolometric & synthetic integrals.
        let (mag_bol, bol_flux) =
            calculate_bolometric_phot_mut(w, &mut cleaned)?;

        let mut filter_mags = Vec::with_capacity(self.filters.len());
        if t_eff.is_nan() || t_eff < 0.0 {
            filter_mags.resize(self.filters.len(), -1.0);
            return Err(ColorsError::HistoryEvalFailed {
                output: Box::new(ColorsEvalOutput {
                    mag_bol,
                    flux_bol: bol_flux,
                    interp_rad,
                    filter_mags,
                }),
                is_io: false,
                reason: format!("t_eff ({t_eff}) must be >= 0"),
            });
        }

        if write_csv && self.make_csv && !self.results_dir.exists() {
            let _ = fs::create_dir_all(&self.results_dir);
        }

        // Upstream `colors/private/synthetic.f90:55` resets `ierr = 0` at the
        // start of each `calculate_synthetic` call, so earlier per-filter CSV
        // failures leave `-1.0` without aborting and only the last filter's
        // `ierr` reaches `star/private/history.f90:294`.
        let mut last_csv_err: Option<String> = None;
        for (idx, filt) in self.filters.iter().enumerate() {
            last_csv_err = None;
            let f_on_sed = &self.filters_on_sed_grid[idx];
            if write_csv && self.make_csv {
                if let Err(err) = write_sed_csv(
                    &self.results_dir,
                    filt,
                    w,
                    &cleaned,
                    f_on_sed,
                    self.sed_per_model,
                    model_number,
                ) {
                    filter_mags.push(-1.0);
                    last_csv_err = Some(err.to_string());
                    continue;
                }
            }
            let convolved: Vec<f64> = (0..n)
                .map(|i| convolve_at(cleaned[i], f_on_sed[i], i, n))
                .collect();
            let norm = self.filter_norm_integrals[idx];
            let syn_flux = if norm > 0.0 {
                let int_flux =
                    crate::utils::simpson_integration_fn(w, n, |i| {
                        // `synthetic.o:0x1f80-0x1fd2` (#1606).
                        spyres_math::f_mul_mesa(w[i], convolved[i])
                    })?;
                // `synthetic.o:0x19f7` (#1606).
                spyres_math::f_div_mesa(int_flux, norm)
            } else {
                calculate_synthetic_flux(w, &convolved, f_on_sed)?
            };
            // `zero_point = -1.0_dp` for an unknown system
            // (`colors_history.f90:126-127`).
            let zp = self.mag_system.map_or(-1.0, |sys| filt.zero_point(sys));
            if zp > 0.0 && syn_flux > 0.0 {
                filter_mags.push(mesa_neg_2p5_log10(spyres_math::f_div_mesa(
                    syn_flux, zp,
                )));
            } else {
                filter_mags.push(f64::MAX);
            }
        }

        let output = ColorsEvalOutput {
            mag_bol,
            flux_bol: bol_flux,
            interp_rad,
            filter_mags,
        };
        if let Some(reason) = last_csv_err {
            return Err(ColorsError::HistoryEvalFailed {
                output: Box::new(output),
                is_io: true,
                reason,
            });
        }
        Ok(output)
    }
}

/// Clamps `[M/H]` with Fortran `max(min_m_div_h, min(max_m_div_h, m_div_h))`
/// (`star/private/history.f90:287`, `history.o: +0x1906..+0x1916`), matching
/// gfortran `minsd`/`maxsd` `NaN` semantics without panicking when
/// `lu_meta_min > lu_meta_max`.
#[inline]
pub(crate) fn clamp_m_div_h(
    raw: f64,
    lu_meta_min: f64,
    lu_meta_max: f64,
) -> f64 {
    spyres_math::f_max_mesa(
        lu_meta_min,
        spyres_math::f_min_mesa(raw, lu_meta_max),
    )
}

#[cfg(test)]
#[path = "../unit_tests/inline/loader.rs"]
mod tests;
