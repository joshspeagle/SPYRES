// SPDX-License-Identifier: GPL-3.0-or-later
//! Lazy MESA file-stencil (`!cube_loaded`) SED cache and interpolators
//! (`colors/private/colors_utils.f90:685-1058`, `hermite_interp.f90:71-165`,
//! `linear_interp.f90:80-170`, `knn_interp.f90:109-180,279-368`).

use std::path::{Path, PathBuf};

use crate::sed_cube::SedCube;
use crate::types::ColorsError;
use crate::utils::{
    dilute_flux, find_bracket_index, interp_linear_internal, is_dummy_axis,
    nan_skipping_min_max,
};

use super::atmosphere::{
    load_lookup_table_entries, load_sed_file, unique_sorted_axis,
};

const SED_MEM_CACHE_CAP: usize = 256;

/// On-demand MESA-parity SED directory grid with 256-slot circular memory
/// cache and stencil cache (`!cube_loaded` fallback path).
#[derive(Debug, Clone)]
pub struct SedFileGrid {
    dir: PathBuf,
    lu_file_names: Vec<String>,
    lu_teff: Vec<f64>,
    lu_logg: Vec<f64>,
    lu_meta: Vec<f64>,
    u_teff: Vec<f64>,
    u_logg: Vec<f64>,
    u_meta: Vec<f64>,
    grid_to_lu: Vec<usize>,
    fallback_wavelengths: Option<Vec<f64>>,
    mcache_nlam: usize,
    mcache_next: usize,
    mcache_entries: Vec<(usize, Vec<f64>)>,
    stencil_cell: Option<(usize, usize, usize)>,
    stencil_bounds: Option<(usize, usize, usize, usize, usize, usize)>,
    stencil_cube: Option<SedCube>,
}

impl SedFileGrid {
    /// Loads `lookup_table.csv` from `dir`, builds unique sorted grids
    /// (`build_unique_grids`), and precomputes the 3D `grid_to_lu` map
    /// (`build_grid_to_lu_map`).
    ///
    /// # Errors
    /// Returns [`ColorsError`] if `lookup_table.csv` cannot be read or parsed.
    pub fn from_dir(dir: &Path) -> Result<Self, ColorsError> {
        let rows = load_lookup_table_entries(&dir.join("lookup_table.csv"))?;
        let lu_file_names: Vec<String> =
            rows.iter().map(|r| r.file_name.clone()).collect();
        let lu_teff: Vec<f64> = rows.iter().map(|r| r.teff).collect();
        let lu_logg: Vec<f64> = rows.iter().map(|r| r.logg).collect();
        let lu_meta: Vec<f64> = rows.iter().map(|r| r.meta).collect();
        let mut grid = Self {
            dir: dir.to_path_buf(),
            lu_file_names,
            lu_teff,
            lu_logg,
            lu_meta,
            u_teff: Vec::new(),
            u_logg: Vec::new(),
            u_meta: Vec::new(),
            grid_to_lu: Vec::new(),
            fallback_wavelengths: None,
            mcache_nlam: 0,
            mcache_next: 0,
            mcache_entries: Vec::new(),
            stencil_cell: None,
            stencil_bounds: None,
            stencil_cube: None,
        };
        grid.build_unique_grids();
        grid.build_grid_to_lu_map();
        Ok(grid)
    }

    /// Unique sorted effective temperature grid (`u_teff`).
    #[must_use]
    pub fn u_teff(&self) -> &[f64] {
        &self.u_teff
    }

    /// Unique sorted $\log g$ grid (`u_logg`).
    #[must_use]
    pub fn u_logg(&self) -> &[f64] {
        &self.u_logg
    }

    /// Unique sorted metallicity grid (`u_meta`).
    #[must_use]
    pub fn u_meta(&self) -> &[f64] {
        &self.u_meta
    }

    /// 0-based `grid_to_lu` lookup row index for `(it, ig, im)`.
    #[must_use]
    pub fn grid_to_lu_index(&self, it: usize, ig: usize, im: usize) -> usize {
        let (ng, nm) = (self.u_logg.len(), self.u_meta.len());
        self.grid_to_lu[(it * ng + ig) * nm + im]
    }

    /// Current cached stencil flux `(ist * sg + isg) * sm + ism` at wavelength
    /// index `lam`.
    #[must_use]
    pub fn stencil_cube(&self) -> Option<&SedCube> {
        self.stencil_cube.as_ref()
    }

    /// Rebuilds `(u_teff, u_logg, u_meta)` (`colors_utils.f90:685-741`).
    pub fn build_unique_grids(&mut self) {
        self.u_teff = unique_sorted_axis(self.lu_teff.iter().copied());
        self.u_logg = unique_sorted_axis(self.lu_logg.iter().copied());
        self.u_meta = unique_sorted_axis(self.lu_meta.iter().copied());
    }

    /// Builds `grid_to_lu` L1 nearest-row mapping
    /// (`colors_utils.f90:748-791`).
    pub fn build_grid_to_lu_map(&mut self) {
        const TOL: f64 = 1.0e-10;
        let (nt, ng, nm) =
            (self.u_teff.len(), self.u_logg.len(), self.u_meta.len());
        self.grid_to_lu = Vec::with_capacity(nt * ng * nm);
        for &tv in &self.u_teff {
            for &gv in &self.u_logg {
                for &mv in &self.u_meta {
                    let mut best_idx = 0usize;
                    let mut best_dist = f64::MAX;
                    for (idx, ((&lt, &lg), &lm)) in self
                        .lu_teff
                        .iter()
                        .zip(self.lu_logg.iter())
                        .zip(self.lu_meta.iter())
                        .enumerate()
                    {
                        let dist =
                            (lt - tv).abs() + (lg - gv).abs() + (lm - mv).abs();
                        if dist < best_dist {
                            best_dist = dist;
                            best_idx = idx;
                        }
                        if best_dist < TOL {
                            break;
                        }
                    }
                    self.grid_to_lu.push(best_idx);
                }
            }
        }
    }

    /// Loads an SED flux vector by 0-based `lu_idx` using MESA's 256-slot
    /// circular cache and `interp_linear_internal` wavelength alignment
    /// (`colors_utils.f90:963-1058`).
    ///
    /// # Errors
    /// Returns [`ColorsError`] if reading or interpolating the SED file fails.
    pub fn load_sed_cached(
        &mut self,
        lu_idx: usize,
    ) -> Result<Vec<f64>, ColorsError> {
        for (slot_key, cached) in &self.mcache_entries {
            if *slot_key == lu_idx {
                return Ok(cached.clone());
            }
        }
        let fpath = self.dir.join(&self.lu_file_names[lu_idx]);
        let (sed_wave, mut flux) = load_sed_file(&fpath)?;
        if self.fallback_wavelengths.is_none() {
            self.fallback_wavelengths = Some(sed_wave.clone());
        }
        let n_lam = flux.len();
        if self.mcache_nlam == 0 {
            self.mcache_nlam = n_lam;
        } else if n_lam != self.mcache_nlam {
            let target_wave =
                self.fallback_wavelengths.as_deref().ok_or_else(|| {
                    ColorsError::InvalidData {
                        context: "load_sed_cached",
                        detail: String::from(
                            "canonical fallback wavelengths unset",
                        ),
                    }
                })?;
            flux = interp_linear_internal(target_wave, &sed_wave, &flux)?;
        }
        if self.mcache_entries.len() < SED_MEM_CACHE_CAP {
            self.mcache_entries.push((lu_idx, flux.clone()));
        } else {
            self.mcache_entries[self.mcache_next] = (lu_idx, flux.clone());
        }
        self.mcache_next = (self.mcache_next + 1) % SED_MEM_CACHE_CAP;
        Ok(flux)
    }

    /// Loads an inclusive stencil `[lo_t..=hi_t, lo_g..=hi_g, lo_m..=hi_m]` into
    /// `self.stencil_cube` (`colors_utils.f90:906-956`).
    ///
    /// # Errors
    /// Returns [`ColorsError`] if any stencil SED fails to load or has
    /// inconsistent length after alignment.
    pub fn load_stencil(
        &mut self,
        lo_t: usize,
        hi_t: usize,
        lo_g: usize,
        hi_g: usize,
        lo_m: usize,
        hi_m: usize,
    ) -> Result<(), ColorsError> {
        let st = hi_t - lo_t + 1;
        let sg = hi_g - lo_g + 1;
        let sm = hi_m - lo_m + 1;
        let mut n_lambda = 0usize;
        let mut flat = Vec::new();
        for it in lo_t..=hi_t {
            for ig in lo_g..=hi_g {
                for im in lo_m..=hi_m {
                    let lu_idx = self.grid_to_lu_index(it, ig, im);
                    let sed_flux = self.load_sed_cached(lu_idx)?;
                    if n_lambda == 0 {
                        n_lambda = sed_flux.len();
                        flat = Vec::with_capacity(st * sg * sm * n_lambda);
                    } else if sed_flux.len() != n_lambda {
                        return Err(ColorsError::InvalidArrayLength {
                            context: "load_stencil",
                            got: sed_flux.len(),
                            expected: n_lambda,
                        });
                    }
                    flat.extend_from_slice(&sed_flux[..n_lambda]);
                }
            }
        }
        let wavelengths = self
            .fallback_wavelengths
            .as_ref()
            .map(|w| w[..n_lambda].to_vec())
            .unwrap_or_default();
        let cube = SedCube::from_dense(
            self.u_teff[lo_t..=hi_t].to_vec(),
            self.u_logg[lo_g..=hi_g].to_vec(),
            self.u_meta[lo_m..=hi_m].to_vec(),
            wavelengths,
            flat,
        )?;
        self.stencil_cube = Some(cube);
        self.stencil_bounds = Some((lo_t, hi_t, lo_g, hi_g, lo_m, hi_m));
        Ok(())
    }

    fn ensure_stencil(
        &mut self,
        teff: f64,
        log_g: f64,
        metallicity: f64,
        extend_for_hermite: bool,
    ) -> Result<&SedCube, ColorsError> {
        let i_t = find_bracket_index(&self.u_teff, teff);
        let i_g = find_bracket_index(&self.u_logg, log_g);
        let i_m = find_bracket_index(&self.u_meta, metallicity);
        let (nt, ng, nm) =
            (self.u_teff.len(), self.u_logg.len(), self.u_meta.len());
        let axis_bounds = |i: usize, n: usize| -> (usize, usize) {
            if n < 2 {
                (0, 0)
            } else if extend_for_hermite {
                (i.saturating_sub(1), (i + 2).min(n - 1))
            } else {
                (i, (i + 1).min(n - 1))
            }
        };
        let (lo_t, hi_t) = axis_bounds(i_t, nt);
        let (lo_g, hi_g) = axis_bounds(i_g, ng);
        let (lo_m, hi_m) = axis_bounds(i_m, nm);
        let bounds = (lo_t, hi_t, lo_g, hi_g, lo_m, hi_m);
        if self.stencil_cell != Some((i_t, i_g, i_m))
            || self.stencil_bounds != Some(bounds)
            || self.stencil_cube.is_none()
        {
            self.load_stencil(lo_t, hi_t, lo_g, hi_g, lo_m, hi_m)?;
            self.stencil_cell = Some((i_t, i_g, i_m));
        }
        self.stencil_cube.as_ref().ok_or(ColorsError::InvalidData {
            context: "ensure_stencil",
            detail: String::from("stencil cube failed to initialize"),
        })
    }

    /// Evaluates the diluted observed SED via on-demand cubic Hermite file
    /// stencils (`hermite_interp.f90:27-165`).
    ///
    /// # Errors
    /// Returns [`ColorsError`] if stencil loading fails.
    pub fn construct_sed_hermite(
        &mut self,
        teff: f64,
        log_g: f64,
        metallicity: f64,
        r: f64,
        d: f64,
    ) -> Result<(Vec<f64>, Vec<f64>), ColorsError> {
        let cube = self.ensure_stencil(teff, log_g, metallicity, true)?;
        let flux =
            cube.eval_sed_hermite_generic(teff, log_g, metallicity, r, d);
        Ok((cube.wavelengths.clone(), flux))
    }

    /// Evaluates the diluted observed SED via on-demand trilinear file
    /// stencils (`linear_interp.f90:42-170`).
    ///
    /// # Errors
    /// Returns [`ColorsError`] if stencil loading fails.
    pub fn construct_sed_linear(
        &mut self,
        teff: f64,
        log_g: f64,
        metallicity: f64,
        r: f64,
        d: f64,
    ) -> Result<(Vec<f64>, Vec<f64>), ColorsError> {
        let cube = self.ensure_stencil(teff, log_g, metallicity, false)?;
        let flux = cube.eval_sed_trilinear(teff, log_g, metallicity, r, d);
        Ok((cube.wavelengths.clone(), flux))
    }

    /// Evaluates the diluted observed SED via on-demand 4-NN lookup-table file
    /// blending (`knn_interp.f90:40-66,109-180,279-368`).
    ///
    /// Note that MESA's file-fallback KNN path selects the 4 nearest neighbors
    /// in normalized `[0, 1]^3` space via `get_closest_stellar_models`, loads
    /// their SEDs starting from `closest[0]`, and blends with **unnormalized**
    /// Euclidean inverse-distance weights.
    ///
    /// # Errors
    /// Returns [`ColorsError`] if lookup selection or SED loading fails.
    pub fn construct_sed_knn(
        &mut self,
        teff: f64,
        log_g: f64,
        metallicity: f64,
        r: f64,
        d: f64,
    ) -> Result<(Vec<f64>, Vec<f64>), ColorsError> {
        let closest = get_closest_stellar_models(
            teff,
            log_g,
            metallicity,
            &self.lu_teff,
            &self.lu_logg,
            &self.lu_meta,
        )?;
        let mut model_fluxes = Vec::with_capacity(4);
        let f0 = self.load_sed_cached(closest[0])?;
        let n_points = f0.len();
        let common_wavelengths = self
            .fallback_wavelengths
            .as_ref()
            .ok_or_else(|| ColorsError::InvalidData {
                context: "construct_sed_knn",
                detail: String::from("fallback wavelengths unset"),
            })?[..n_points]
            .to_vec();
        model_fluxes.push(f0);
        for &lu_idx in &closest[1..] {
            let fl = self.load_sed_cached(lu_idx)?;
            model_fluxes.push(fl);
        }
        let mut weights = [0.0_f64; 4];
        for (i, &lu_idx) in closest.iter().enumerate() {
            let dt = self.lu_teff[lu_idx] - teff;
            let dg = self.lu_logg[lu_idx] - log_g;
            let dm = self.lu_meta[lu_idx] - metallicity;
            let mut dist = (dt * dt + dg * dg + dm * dm).sqrt();
            if dist == 0.0 {
                dist = 1.0e-10;
            }
            weights[i] = 1.0 / dist;
        }
        let sum_w: f64 = weights.iter().sum();
        for w in &mut weights {
            *w /= sum_w;
        }
        let mut interp_flux = vec![0.0_f64; n_points];
        for (w, mf) in weights.iter().zip(model_fluxes.iter()) {
            for (dst, &src) in interp_flux.iter_mut().zip(mf[..n_points].iter())
            {
                *dst += *w * src;
            }
        }
        Ok((common_wavelengths, dilute_flux(&interp_flux, r, d)))
    }
}

/// Finds the 4 closest stellar model 0-based indices in normalized `[0, 1]^3`
/// parameter space (`colors/private/knn_interp.f90:279-368`).
///
/// # Errors
/// Returns [`ColorsError::InvalidArrayLength`] if the lookup arrays differ in
/// length or contain fewer than 4 points (`DECISIONS #43`, `#1288`).
pub fn get_closest_stellar_models(
    teff: f64,
    log_g: f64,
    metallicity: f64,
    lu_teff: &[f64],
    lu_logg: &[f64],
    lu_meta: &[f64],
) -> Result<[usize; 4], ColorsError> {
    let n = lu_teff.len();
    if lu_logg.len() != n || lu_meta.len() != n || n < 4 {
        let got = if lu_logg.len() != n {
            lu_logg.len()
        } else if lu_meta.len() != n {
            lu_meta.len()
        } else {
            n
        };
        return Err(ColorsError::InvalidArrayLength {
            context: "get_closest_stellar_models",
            got,
            expected: n.max(4),
        });
    }
    let (t_min, t_max) = nan_skipping_min_max(lu_teff);
    let (g_min, g_max) = nan_skipping_min_max(lu_logg);
    let (m_min, m_max) = nan_skipping_min_max(lu_meta);
    let t_span = t_max - t_min;
    let g_span = g_max - g_min;
    let m_span = m_max - m_min;
    let norm_t = (teff - t_min) / t_span;
    let norm_g = (log_g - g_min) / g_span;
    let norm_m = (metallicity - m_min) / m_span;
    let use_t = !is_dummy_axis(lu_teff);
    let use_g = !is_dummy_axis(lu_logg);
    let use_m = !is_dummy_axis(lu_meta);

    // Match `knn_interp.f90:295` (`min_distances = huge(1.0)` single precision).
    let mut min_distances = [f64::from(f32::MAX); 4];
    let mut indices = [usize::MAX; 4];

    for i in 0..n {
        let mut teff_dist = 0.0_f64;
        let mut logg_dist = 0.0_f64;
        let mut meta_dist = 0.0_f64;
        if t_span > 0.0 {
            let scaled = (lu_teff[i] - t_min) / t_span;
            teff_dist = scaled - norm_t;
        }
        if g_span > 0.0 {
            let scaled = (lu_logg[i] - g_min) / g_span;
            logg_dist = scaled - norm_g;
        }
        if m_span > 0.0 {
            let scaled = (lu_meta[i] - m_min) / m_span;
            meta_dist = scaled - norm_m;
        }
        let mut distance = 0.0_f64;
        if use_t {
            distance += teff_dist * teff_dist;
        }
        if use_g {
            distance += logg_dist * logg_dist;
        }
        if use_m {
            distance += meta_dist * meta_dist;
        }
        for j in 0..4 {
            if distance < min_distances[j] {
                for s in ((j + 1)..4).rev() {
                    min_distances[s] = min_distances[s - 1];
                    indices[s] = indices[s - 1];
                }
                min_distances[j] = distance;
                indices[j] = i;
                break;
            }
        }
    }

    if indices.iter().any(|&idx| idx == usize::MAX) {
        return Err(ColorsError::InvalidData {
            context: "get_closest_stellar_models",
            detail: String::from(
                "fewer than 4 finite normalized distances found",
            ),
        });
    }
    Ok(indices)
}
