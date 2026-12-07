// SPDX-License-Identifier: GPL-3.0-or-later
//! 4D Stellar Atmosphere Spectral Energy Distribution (SED) cube representation
//! and built-in Kurucz2003 + Johnson loader
//! (`colors/private/colors_utils.f90`).
//!
//! Stores the atmosphere parameter axes $(T_{\mathrm{eff}}, \log g,
//! [\mathrm{M/H}])$, the canonical wavelength grid $\lambda$ (`1199` points in
//! $[147.2, 1.6 \times 10^6]\,\mathrm{\AA}$), the surface flux spectra
//! $F_\lambda(T_{\mathrm{eff}}, \log g, [\mathrm{M/H}], \lambda)$, and the
//! 7 Johnson filter transmission curves pre-interpolated onto $\lambda$ along
//! with their photon-counting denominator integrals $\int S_\lambda \lambda\,
//! d\lambda$.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use rayon::prelude::*;
use spyres_autodiff::DualOrder1;

use crate::filters_data::{
    JOHNSON_FILTERS, NUM_COLORS_OUT, NUM_JOHNSON_FILTERS,
};
use crate::types::{ColorsError, MagSystem, SedInterpMethod};
use crate::utils::{interpolate_array, simpson_integration_fn};

/// First half of the built-in full $76 \times 11 \times 8 \times 1199$
/// `Kurucz2003all` (`lcb98cor`) dense SED cube asset.
const BUILTIN_KURUCZ_BYTES_A: &[u8] =
    include_bytes!("../data/builtin_kurucz_johnson_a.bin");
/// Second half of the built-in full $76 \times 11 \times 8 \times 1199$
/// `Kurucz2003all` (`lcb98cor`) dense SED cube asset.
const BUILTIN_KURUCZ_BYTES_B: &[u8] =
    include_bytes!("../data/builtin_kurucz_johnson_b.bin");
const COLORS_CACHE_MAGIC: &[u8; 8] = b"FMCOLCA1";

/// Return type of [`SedCube::precompute_johnson_filters`].
///
/// Bundles the 7 resampled filter transmission vectors, their
/// wavelength-weighted counterparts $S_\lambda(\lambda_i)\,\lambda_i$, their
/// photon-counting normalization integrals $\int S_\lambda \lambda\,d\lambda$,
/// and the precomputed 3-point non-uniform Simpson panel weights
/// `[c0, c1, c2]` along the canonical SED wavelength grid.
type PrecomputedFilters = (
    [Vec<f64>; NUM_JOHNSON_FILTERS],
    [Vec<f64>; NUM_JOHNSON_FILTERS],
    [f64; NUM_JOHNSON_FILTERS],
    Vec<[f64; 3]>,
);

/// 4D stellar atmosphere SED lookup cube over
/// $(T_{\mathrm{eff}}, \log g, [\mathrm{M/H}], \lambda)$.
#[derive(Debug, Clone)]
pub struct SedCube {
    /// Effective temperature axis $T_{\mathrm{eff}}$ in $\mathrm{K}$ (`nt`).
    pub teff_grid: Vec<f64>,
    /// Log10 surface gravity axis $\log_{10}(g / \mathrm{cm\,s^{-2}})$ (`ng`).
    pub logg_grid: Vec<f64>,
    /// Metallicity axis $[\mathrm{M/H}]$ in dex (`nm`).
    pub meta_grid: Vec<f64>,
    /// Canonical wavelength grid $\lambda$ in $\mathrm{\AA}$ (`n_lambda`).
    pub wavelengths: Vec<f64>,
    /// Mapping from `(it * ng + ig) * nm + im` to SED slot index in
    /// `sed_table`.
    pub slot_map: Vec<usize>,
    /// Flattened SED flux table of shape `(n_slots, n_lambda)`.
    pub sed_table: Vec<f64>,
    /// Populated lookup-table $T_{\mathrm{eff}}$ coordinates (`n_lu`) for
    /// [`crate::compute_interp_radius_lookup`].
    pub lu_teff: Vec<f64>,
    /// Populated lookup-table $\log g$ coordinates (`n_lu`) for
    /// [`crate::compute_interp_radius_lookup`].
    pub lu_logg: Vec<f64>,
    /// Populated lookup-table $[\mathrm{M/H}]$ coordinates (`n_lu`) for
    /// [`crate::compute_interp_radius_lookup`].
    pub lu_meta: Vec<f64>,
    /// Johnson `B, I, J, M, R, U, V` filter transmission curves resampled onto
    /// `wavelengths`, each of length `n_lambda`.
    pub filters_on_sed_grid: [Vec<f64>; NUM_JOHNSON_FILTERS],
    /// Precomputed wavelength-weighted filter curves $S_\lambda(\lambda_i)\,
    /// \lambda_i$ for each Johnson filter, each of length `n_lambda`.
    pub filters_weighted_on_sed_grid: [Vec<f64>; NUM_JOHNSON_FILTERS],
    /// Precomputed photon-counting denominator
    /// $\int S_\lambda(\lambda)\,\lambda\,d\lambda$ for each Johnson filter.
    pub filter_norm_integrals: [f64; NUM_JOHNSON_FILTERS],
    /// Precomputed non-uniform Simpson panel weights `[c0, c1, c2]` for each
    /// consecutive 3-node panel `2 * p ..= 2 * p + 2` along `wavelengths`.
    pub simpson_panels: Vec<[f64; 3]>,
}

impl SedCube {
    /// Parses the full $76 \times 11 \times 8 \times 1199$ `Kurucz2003all`
    /// (`lcb98cor`) dense SED cube from the compile-time embedded
    /// `builtin_kurucz_johnson.bin` asset (or from an explicit
    /// `SPYRES_DATA_DIR` / `MESA_DIR` `flux_cube.bin` override when set),
    /// loading all `6,688` slots with a 1-to-1 `slot_map` and zero
    /// nearest-neighbor node substitution.
    ///
    /// # Errors
    /// Returns [`ColorsError::BinaryParseError`] if the binary payload is
    /// truncated or malformed.
    pub fn from_builtin() -> Result<Self, ColorsError> {
        if let Some(flux_path) = resolve_mesa_flux_cube_path() {
            return Self::from_mesa_flux_cube(&flux_path);
        }
        let mut combined = Vec::with_capacity(
            BUILTIN_KURUCZ_BYTES_A.len() + BUILTIN_KURUCZ_BYTES_B.len(),
        );
        combined.extend_from_slice(BUILTIN_KURUCZ_BYTES_A);
        combined.extend_from_slice(BUILTIN_KURUCZ_BYTES_B);
        Self::from_binary_bytes(&combined)
    }

    /// Load the complete $76 \times 11 \times 8 \times 1199$ Fortran stream
    /// binary `flux_cube.bin` (or `lcb98cor.dat` binary cube) with zero
    /// nearest-neighbor node copying.
    ///
    /// # Errors
    /// Returns [`ColorsError`] if the file cannot be read or has invalid
    /// dimensions.
    #[allow(clippy::missing_panics_doc)]
    pub fn from_mesa_flux_cube(path: &Path) -> Result<Self, ColorsError> {
        let bytes = fs::read(path)
            .map_err(|_| ColorsError::BinaryParseError("read flux_cube.bin"))?;
        if bytes.len() < 16 {
            return Err(ColorsError::BinaryParseError(
                "flux_cube.bin header too short",
            ));
        }
        // Match `colors/private/colors_utils.f90:590-618`: reject non-positive
        // dimensions and validate total byte length with overflow checking.
        let nt_raw = i32::from_le_bytes(bytes[0..4].try_into().unwrap());
        let ng_raw = i32::from_le_bytes(bytes[4..8].try_into().unwrap());
        let nm_raw = i32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let nlam_raw = i32::from_le_bytes(bytes[12..16].try_into().unwrap());
        if nt_raw <= 0 || ng_raw <= 0 || nm_raw <= 0 || nlam_raw <= 0 {
            return Err(ColorsError::BinaryParseError(
                "flux_cube.bin non-positive dimensions",
            ));
        }
        let nt = usize::try_from(nt_raw).map_err(|_| {
            ColorsError::BinaryParseError("flux_cube.bin invalid nt")
        })?;
        let ng = usize::try_from(ng_raw).map_err(|_| {
            ColorsError::BinaryParseError("flux_cube.bin invalid ng")
        })?;
        let nm = usize::try_from(nm_raw).map_err(|_| {
            ColorsError::BinaryParseError("flux_cube.bin invalid nm")
        })?;
        let nlam = usize::try_from(nlam_raw).map_err(|_| {
            ColorsError::BinaryParseError("flux_cube.bin invalid nlam")
        })?;
        let n_cells = nt
            .checked_mul(ng)
            .and_then(|v| v.checked_mul(nm))
            .ok_or(ColorsError::BinaryParseError(
                "flux_cube.bin grid size overflow",
            ))?;
        let n_flux =
            n_cells
                .checked_mul(nlam)
                .ok_or(ColorsError::BinaryParseError(
                    "flux_cube.bin flux size overflow",
                ))?;
        let expected_f64 = nt
            .checked_add(ng)
            .and_then(|v| v.checked_add(nm))
            .and_then(|v| v.checked_add(nlam))
            .and_then(|v| v.checked_add(n_flux))
            .ok_or(ColorsError::BinaryParseError(
                "flux_cube.bin total count overflow",
            ))?;
        let expected_bytes = expected_f64
            .checked_mul(8)
            .and_then(|v| v.checked_add(16))
            .ok_or(ColorsError::BinaryParseError(
                "flux_cube.bin byte size overflow",
            ))?;
        if bytes.len() != expected_bytes {
            return Err(ColorsError::BinaryParseError(
                "flux_cube.bin size mismatch",
            ));
        }
        let mut pos = 16usize;
        let read_vec = |pos: &mut usize, count: usize| -> Vec<f64> {
            let end = *pos + count * 8;
            let v: Vec<f64> = bytes[*pos..end]
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&c| f64::from_le_bytes(c))
                .collect();
            *pos = end;
            v
        };
        let teff_grid = read_vec(&mut pos, nt);
        let logg_grid = read_vec(&mut pos, ng);
        let meta_grid = read_vec(&mut pos, nm);
        let wavelengths = read_vec(&mut pos, nlam);

        // Upstream `flux_cube.bin` is stored in Fortran column-major order
        // `(nt, ng, nm, nlam)` where `it` varies fastest and `ilam` slowest.
        // Transpose into row-major `(nt, ng, nm, nlam)` where `ilam` is
        // contiguous for each `(it, ig, im)` node.
        let raw_payload = &bytes[pos..];
        let mut flux = vec![0.0_f64; n_flux];
        for ilam in 0..nlam {
            let lam_base = ilam * n_cells;
            for im in 0..nm {
                let im_base = lam_base + im * (nt * ng);
                for ig in 0..ng {
                    let ig_base = im_base + ig * nt;
                    for it in 0..nt {
                        let f_idx = ig_base + it;
                        let off = f_idx * 8;
                        let val = f64::from_le_bytes(
                            raw_payload[off..off + 8].try_into().unwrap(),
                        );
                        let c_cell = (it * ng + ig) * nm + im;
                        flux[c_cell * nlam + ilam] = val;
                    }
                }
            }
        }
        Self::from_dense(teff_grid, logg_grid, meta_grid, wavelengths, flux)
    }

    /// Parses a dense `FMCOLCA1` binary SED cube payload (`builtin_kurucz_johnson.bin`).
    ///
    /// # Errors
    /// Returns [`ColorsError::BinaryParseError`] if the binary header or size
    /// is invalid.
    #[allow(clippy::missing_panics_doc)]
    pub fn from_binary_bytes(bytes: &[u8]) -> Result<Self, ColorsError> {
        if bytes.len() < 24 || &bytes[0..8] != COLORS_CACHE_MAGIC {
            return Err(ColorsError::BinaryParseError("invalid cache magic"));
        }
        let nt = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let ng = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let nm = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        let nlam =
            u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize;
        if nt == 0 || ng == 0 || nm == 0 || nlam == 0 {
            return Err(ColorsError::BinaryParseError(
                "cache non-positive dimensions",
            ));
        }
        let n_flux = nt
            .checked_mul(ng)
            .and_then(|v| v.checked_mul(nm))
            .and_then(|v| v.checked_mul(nlam))
            .ok_or(ColorsError::BinaryParseError("cache size overflow"))?;
        let expected_f64 = nt
            .checked_add(ng)
            .and_then(|v| v.checked_add(nm))
            .and_then(|v| v.checked_add(nlam))
            .and_then(|v| v.checked_add(n_flux))
            .ok_or(ColorsError::BinaryParseError("cache count overflow"))?;
        let expected_bytes = expected_f64
            .checked_mul(8)
            .and_then(|v| v.checked_add(24))
            .ok_or(ColorsError::BinaryParseError("cache byte size overflow"))?;
        if bytes.len() != expected_bytes {
            return Err(ColorsError::BinaryParseError("cache size mismatch"));
        }
        let mut pos = 24usize;
        let read_vec = |pos: &mut usize, count: usize| -> Vec<f64> {
            let end = *pos + count * 8;
            let v: Vec<f64> = bytes[*pos..end]
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&c| f64::from_le_bytes(c))
                .collect();
            *pos = end;
            v
        };
        let teff_grid = read_vec(&mut pos, nt);
        let logg_grid = read_vec(&mut pos, ng);
        let meta_grid = read_vec(&mut pos, nm);
        let wavelengths = read_vec(&mut pos, nlam);
        let flux = read_vec(&mut pos, n_flux);
        Self::from_dense(teff_grid, logg_grid, meta_grid, wavelengths, flux)
    }

    /// Constructs a dense [`SedCube`] from explicit coordinate grids and a
    /// flattened row-major flux array of shape `(nt, ng, nm, n_lambda)`.
    ///
    /// # Errors
    /// Returns [`ColorsError::InvalidArrayLength`] if `flux.len()` does not
    /// equal `nt * ng * nm * n_lambda`, or [`ColorsError::InvalidData`] if grid
    /// axes or slot mappings are invalid.
    pub fn from_dense(
        teff_grid: Vec<f64>,
        logg_grid: Vec<f64>,
        meta_grid: Vec<f64>,
        wavelengths: Vec<f64>,
        flux: Vec<f64>,
    ) -> Result<Self, ColorsError> {
        let nt = teff_grid.len();
        let ng = logg_grid.len();
        let nm = meta_grid.len();
        let nlam = wavelengths.len();
        let n_cells = nt
            .checked_mul(ng)
            .and_then(|v| v.checked_mul(nm))
            .ok_or(ColorsError::InvalidData {
                context: "SedCube::from_dense",
                detail: String::from("grid dimension overflow"),
            })?;
        let expected =
            n_cells.checked_mul(nlam).ok_or(ColorsError::InvalidData {
                context: "SedCube::from_dense",
                detail: String::from("flux array dimension overflow"),
            })?;
        if flux.len() != expected {
            return Err(ColorsError::InvalidArrayLength {
                context: "SedCube::from_dense",
                got: flux.len(),
                expected,
            });
        }
        let slot_map: Vec<usize> = (0..n_cells).collect();
        Self::from_indexed(
            teff_grid,
            logg_grid,
            meta_grid,
            wavelengths,
            slot_map,
            flux,
        )
    }

    /// Constructs an indexed [`SedCube`] from explicit coordinate grids, a
    /// row-major `(nt, ng, nm)` `slot_map` into `sed_table`, and a flattened
    /// `(n_slots, n_lambda)` flux buffer (`colors/private/colors_utils.f90:748-791`).
    ///
    /// # Errors
    /// Returns [`ColorsError::InvalidArrayLength`] or [`ColorsError::InvalidData`]
    /// if dimensions, `slot_map`, or `sed_table` lengths are inconsistent.
    pub fn from_indexed(
        teff_grid: Vec<f64>,
        logg_grid: Vec<f64>,
        meta_grid: Vec<f64>,
        wavelengths: Vec<f64>,
        slot_map: Vec<usize>,
        sed_table: Vec<f64>,
    ) -> Result<Self, ColorsError> {
        let nt = teff_grid.len();
        let ng = logg_grid.len();
        let nm = meta_grid.len();
        let nlam = wavelengths.len();
        if nt == 0 || ng == 0 || nm == 0 || nlam < 2 {
            return Err(ColorsError::InvalidData {
                context: "SedCube::from_indexed",
                detail: format!(
                    "expected non-empty axes and >= 2 wavelengths, got \
                     ({nt}, {ng}, {nm}, {nlam})"
                ),
            });
        }
        let n_cells = nt
            .checked_mul(ng)
            .and_then(|v| v.checked_mul(nm))
            .ok_or(ColorsError::InvalidData {
                context: "SedCube::from_indexed",
                detail: String::from("grid dimension overflow"),
            })?;
        if slot_map.len() != n_cells {
            return Err(ColorsError::InvalidArrayLength {
                context: "SedCube::from_indexed (slot_map)",
                got: slot_map.len(),
                expected: n_cells,
            });
        }
        if sed_table.is_empty() || !sed_table.len().is_multiple_of(nlam) {
            return Err(ColorsError::InvalidArrayLength {
                context: "SedCube::from_indexed (sed_table)",
                got: sed_table.len(),
                expected: nlam,
            });
        }
        let n_slots = sed_table.len() / nlam;
        if let Some(&bad_slot) = slot_map.iter().find(|&&s| s >= n_slots) {
            return Err(ColorsError::InvalidData {
                context: "SedCube::from_indexed",
                detail: format!(
                    "slot_map entry {bad_slot} out of bounds for {n_slots} slots"
                ),
            });
        }
        let (
            filters_on_sed_grid,
            filters_weighted_on_sed_grid,
            filter_norm_integrals,
            simpson_panels,
        ) = Self::precompute_johnson_filters(&wavelengths)?;
        let (lu_teff, lu_logg, lu_meta) = populated_lookup_points(
            &teff_grid, &logg_grid, &meta_grid, &slot_map, &sed_table, nlam,
        );
        Ok(Self {
            teff_grid,
            logg_grid,
            meta_grid,
            wavelengths,
            slot_map,
            sed_table,
            lu_teff,
            lu_logg,
            lu_meta,
            filters_on_sed_grid,
            filters_weighted_on_sed_grid,
            filter_norm_integrals,
            simpson_panels,
        })
    }

    /// Overrides the lookup-table coordinates `(lu_teff, lu_logg, lu_meta)`
    /// stored on this [`SedCube`] (for sparse ASCII grids populated from
    /// `lookup_table.csv`).
    ///
    /// # Errors
    /// Returns [`ColorsError::InvalidArrayLength`] if the lookup vectors have
    /// differing lengths (`#1286`, `#1288`).
    pub fn with_lookup_table(
        mut self,
        lu_teff: Vec<f64>,
        lu_logg: Vec<f64>,
        lu_meta: Vec<f64>,
    ) -> Result<Self, ColorsError> {
        let n = lu_teff.len();
        if lu_logg.len() != n || lu_meta.len() != n {
            let got = if lu_logg.len() == n {
                lu_meta.len()
            } else {
                lu_logg.len()
            };
            return Err(ColorsError::InvalidArrayLength {
                context: "SedCube::with_lookup_table",
                got,
                expected: n,
            });
        }
        self.lu_teff = lu_teff;
        self.lu_logg = lu_logg;
        self.lu_meta = lu_meta;
        Ok(self)
    }

    /// Precomputes the 7 Johnson filter transmission curves on `wavelengths`,
    /// their $\lambda$-weighted counterparts, their photon-counting
    /// normalization integrals $\int S_\lambda(\lambda)\,\lambda\,d\lambda$,
    /// and the non-uniform Simpson panel weights `[c0, c1, c2]`.
    fn precompute_johnson_filters(
        wavelengths: &[f64],
    ) -> Result<PrecomputedFilters, ColorsError> {
        let mut on_grid: [Vec<f64>; NUM_JOHNSON_FILTERS] =
            core::array::from_fn(|_| Vec::new());
        let mut weighted_on_grid: [Vec<f64>; NUM_JOHNSON_FILTERS] =
            core::array::from_fn(|_| Vec::new());
        let mut norms = [0.0_f64; NUM_JOHNSON_FILTERS];
        for (idx, filt) in JOHNSON_FILTERS.iter().enumerate() {
            let f_interp = interpolate_array(
                filt.wavelengths,
                filt.transmission,
                wavelengths,
            )?;
            // Pre-multiply transmission by wavelength for photon-counting
            // synthetic photometry and precompute the denominator integral.
            let fw: Vec<f64> = f_interp
                .iter()
                .zip(wavelengths.iter())
                .map(|(&tr, &w)| tr * w)
                .collect();
            norms[idx] =
                simpson_integration_fn(wavelengths, fw.len(), |i| fw[i])?;
            on_grid[idx] = f_interp;
            weighted_on_grid[idx] = fw;
        }
        // Precompute non-uniform Simpson panel weights `[c0, c1, c2]` once
        // along the fixed canonical wavelength grid.
        let n = wavelengths.len();
        let mut panels = Vec::with_capacity(n / 2);
        let mut i = 0usize;
        while i + 2 < n {
            let h1 = wavelengths[i + 1] - wavelengths[i];
            let h2 = wavelengths[i + 2] - wavelengths[i + 1];
            let h12 = h1 + h2;
            let w_outer = h12 / 6.0;
            panels.push([
                w_outer * (2.0 * h1 - h2) / h1,
                w_outer * (h12 * h12) / (h1 * h2),
                w_outer * (2.0 * h2 - h1) / h2,
            ]);
            i += 2;
        }
        Ok((on_grid, weighted_on_grid, norms, panels))
    }

    /// Returns the number of stored SED spectra (`sed_table.len() / wavelengths.len()`).
    #[inline]
    #[must_use]
    pub fn n_seds(&self) -> usize {
        self.sed_table.len() / self.wavelengths.len()
    }

    /// Returns the surface flux spectrum $F_\lambda(\lambda)$ of length
    /// `self.wavelengths.len()` at grid indices `(it, ig, im)`.
    #[inline]
    #[must_use]
    pub fn sed_at(&self, it: usize, ig: usize, im: usize) -> &[f64] {
        let ng = self.logg_grid.len();
        let nm = self.meta_grid.len();
        let nlam = self.wavelengths.len();
        let slot = self.slot_map[(it * ng + ig) * nm + im];
        let start = slot * nlam;
        &self.sed_table[start..start + nlam]
    }

    /// Evaluates `eval_colors_generic` with `DualOrder1<4>` seeded on
    /// `(teff, log_g, metallicity, r)` at fixed distance `d`.
    ///
    /// # Errors
    /// Returns [`ColorsError`] if quadrature fails.
    pub fn eval_colors_dual(
        &self,
        teff: f64,
        log_g: f64,
        metallicity: f64,
        r: f64,
        d: f64,
        mag_system: MagSystem,
    ) -> Result<[DualOrder1<4>; NUM_COLORS_OUT], ColorsError> {
        let t_d = DualOrder1::<4>::independent(teff, 0);
        let g_d = DualOrder1::<4>::independent(log_g, 1);
        let m_d = DualOrder1::<4>::independent(metallicity, 2);
        let r_d = DualOrder1::<4>::independent(r, 3);
        let d_d = DualOrder1::<4>::constant(d);
        self.eval_colors_generic(t_d, g_d, m_d, r_d, d_d, mag_system)
    }

    /// Evaluates `eval_colors` across multiple stellar models/zones in parallel
    /// via `rayon`.
    ///
    /// # Errors
    /// Returns [`ColorsError`] if input slice lengths differ or quadrature
    /// fails.
    pub fn eval_colors_zones(
        &self,
        teff: &[f64],
        log_g: &[f64],
        metallicity: &[f64],
        r: &[f64],
        d: f64,
        mag_system: MagSystem,
        method: SedInterpMethod,
    ) -> Result<Vec<[f64; NUM_COLORS_OUT]>, ColorsError> {
        let n = teff.len();
        if log_g.len() != n || metallicity.len() != n || r.len() != n {
            let got = if log_g.len() != n {
                log_g.len()
            } else if metallicity.len() != n {
                metallicity.len()
            } else {
                r.len()
            };
            return Err(ColorsError::InvalidArrayLength {
                context: "eval_colors_zones",
                got,
                expected: n,
            });
        }
        (0..n)
            .into_par_iter()
            .map(|idx| {
                self.eval_colors(
                    teff[idx],
                    log_g[idx],
                    metallicity[idx],
                    r[idx],
                    d,
                    mag_system,
                    method,
                )
            })
            .collect()
    }
}

fn builtin_sed_cube_cell() -> &'static Arc<SedCube> {
    static CUBE: OnceLock<Arc<SedCube>> = OnceLock::new();
    CUBE.get_or_init(|| {
        Arc::new(
            SedCube::from_builtin()
                .expect("built-in Kurucz2003 SED cube must parse"),
        )
    })
}

/// Lazily initialized singleton for the built-in `Kurucz2003all` + `Johnson`
/// [`SedCube`].
///
/// # Panics
/// Panics only if the compile-time embedded `builtin_kurucz_johnson.bin` asset
/// is corrupted.
#[must_use]
pub fn builtin_sed_cube() -> &'static SedCube {
    builtin_sed_cube_cell().as_ref()
}

/// Returns a shared [`Arc`] handle to the lazily initialized built-in
/// `Kurucz2003all` + `Johnson` [`SedCube`] singleton without cloning it.
///
/// # Panics
/// Panics only if the compile-time embedded `builtin_kurucz_johnson.bin` asset
/// is corrupted.
#[must_use]
pub fn builtin_sed_cube_arc() -> Arc<SedCube> {
    Arc::clone(builtin_sed_cube_cell())
}

/// Extracts the Cartesian `(teff, logg, meta)` coordinates whose SED slot has
/// at least one non-zero flux entry (or falls back to the full Cartesian grid
/// if every slot is zero), matching sparse atmosphere lookup tables.
pub(crate) fn populated_lookup_points(
    teff_grid: &[f64],
    logg_grid: &[f64],
    meta_grid: &[f64],
    slot_map: &[usize],
    sed_table: &[f64],
    nlam: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let ng = logg_grid.len();
    let nm = meta_grid.len();
    let mut lu_t = Vec::new();
    let mut lu_g = Vec::new();
    let mut lu_m = Vec::new();
    for (it, &t) in teff_grid.iter().enumerate() {
        for (ig, &g) in logg_grid.iter().enumerate() {
            for (im, &m) in meta_grid.iter().enumerate() {
                let slot = slot_map[(it * ng + ig) * nm + im];
                let start = slot * nlam;
                if sed_table[start..start + nlam].iter().any(|&f| f != 0.0) {
                    lu_t.push(t);
                    lu_g.push(g);
                    lu_m.push(m);
                }
            }
        }
    }
    if lu_t.is_empty() {
        for &t in teff_grid {
            for &g in logg_grid {
                for &m in meta_grid {
                    lu_t.push(t);
                    lu_g.push(g);
                    lu_m.push(m);
                }
            }
        }
    }
    (lu_t, lu_g, lu_m)
}

fn resolve_mesa_flux_cube_path() -> Option<PathBuf> {
    let candidates = [
        "colors_data/stellar_models/Kurucz2003all/flux_cube.bin",
        "colors_data/lcb98cor.dat",
        "stellar_models/Kurucz2003all/flux_cube.bin",
        "data/colors_data/stellar_models/Kurucz2003all/flux_cube.bin",
    ];
    for var in ["SPYRES_DATA_DIR", "MESA_DIR"] {
        if let Ok(base) = std::env::var(var) {
            let bp = PathBuf::from(base);
            for rel in &candidates {
                let p = bp.join(rel);
                if p.is_file() {
                    return Some(p);
                }
            }
        }
    }
    None
}
