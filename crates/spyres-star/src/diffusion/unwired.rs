// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired MESA `26.4.1` diffusion classification and `'mombarg'` radiative
//! acceleration routines ported verbatim:
//! - `get_min_number_of_classes`, `get_max_number_of_classes`,
//!   `get_diffusion_classes` (`star/private/diffusion.f90:1888-1965`)
//! - `calc_g_rad_mombarg`, `set1_g_rad_mombarg`
//!   (`star/private/diffusion_procs.f90:1214-1462`) with internal
//!   `op_eval_mombarg` / `kap_lib` gamma-grid helpers backed by
//!   `spyres_kap::op_mono::{MasterGrid, Interpolator}`.

use rayon::prelude::*;
use spyres_chem::NuclideCatalog;
use spyres_const::PI;
use spyres_kap::op_mono::cubic_interpolator::Interpolator;
use spyres_kap::op_mono::{MasterGrid, NEL, NP};
use spyres_math::{exp10, libm_log10};

use crate::controls::StarError;
use crate::diffusion::procs::{Set1, LOG10_G_RAD_UNSET_BITS};

/// Fixed 4-class count returned by [`get_min_number_of_classes`]
/// (`diffusion_min_nc` in `star/private/diffusion.f90:1891`).
pub const DIFFUSION_MIN_NC: usize = 4;

/// Number of Mombarg gamma-grid partitions (`ngp = 2` in
/// `star/private/diffusion_procs.f90:36` and `kap/public/kap_lib.f90:35`).
pub const NGP: usize = 2;

const LOG_C: f64 = 10.476_820_702_927_927;
const LOG10_BOHR_RADIUS_SQR: f64 = -16.552_80;
const LOG_NA: f64 = 23.779_750_912_481_397;
const DIFF_V: f64 = 1.055_297_611_731_974_8 - 0.000_105_655_165_898_926_75;
const AMU_G: f64 = 1.660_538_782e-24;

const OP_ELEMENT_NAMES: [&str; NEL] = [
    "h1", "he4", "c12", "n14", "o16", "ne20", "na23", "mg24", "al27", "si28",
    "s32", "ar40", "ca40", "cr52", "mn55", "fe56", "ni58",
];

const IZ_RAD2: [i32; NEL] = [
    1, 2, 6, 7, 8, 10, 11, 12, 13, 14, 16, 18, 20, 24, 25, 26, 28,
];

fn format_char8_class_name(iso_name: &str) -> String {
    let s = format!("c_{}", iso_name.trim());
    s.chars().take(8).collect()
}

fn lookup_nuclide_id(
    catalog: &NuclideCatalog,
    name: &str,
) -> Result<usize, StarError> {
    catalog.get_by_name(name).map(|e| e.chem_id).ok_or_else(|| {
        StarError::InvalidInput(format!(
            "chem_isos missing nuclide '{name}' \
             (star/private/diffusion.f90:1904-1907)"
        ))
    })
}

/// Builds the 4-class diffusion table (`h`, `he`, `o`, `fe`) and returns
/// `(class_0based, class_chem_id, class_name)` (`get_min_number_of_classes`
/// in `star/private/diffusion.f90:1888-1920`).
///
/// Class indices are 0-based (`0 = c_h`, `1 = c_he`, `2 = c_o`, `3 = c_fe`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if any `chem_id[i]` is missing from
/// [`NuclideCatalog::builtin_ref`] (`#169` invalid index guard).
pub fn get_min_number_of_classes(
    chem_id: &[usize],
) -> Result<
    (
        Vec<usize>,
        [usize; DIFFUSION_MIN_NC],
        [String; DIFFUSION_MIN_NC],
    ),
    StarError,
> {
    let catalog = NuclideCatalog::builtin_ref();
    let class_name = [
        String::from("c_h"),
        String::from("c_he"),
        String::from("c_o"),
        String::from("c_fe"),
    ];
    let class_chem_id = [
        lookup_nuclide_id(catalog, "h1")?,
        lookup_nuclide_id(catalog, "he4")?,
        lookup_nuclide_id(catalog, "o16")?,
        lookup_nuclide_id(catalog, "fe56")?,
    ];
    let mut class = vec![0_usize; chem_id.len()];
    for (i, &cid) in chem_id.iter().enumerate() {
        let iso = catalog.get_by_id(cid).ok_or_else(|| {
            StarError::InvalidInput(format!(
                "get_min_number_of_classes: invalid chem_id {cid} \
                 (star/private/diffusion.f90:1909; #169)"
            ))
        })?;
        #[allow(clippy::cast_precision_loss)]
        let a = iso.z_plus_n as f64;
        class[i] = if a < 3.0 {
            0
        } else if a < 12.0 {
            1
        } else if a < 20.0 {
            2
        } else {
            3
        };
    }
    Ok((class, class_chem_id, class_name))
}

/// Builds a 1-to-1 per-isotope diffusion class table and returns
/// `(class_0based, class_chem_id, class_name)` (`get_max_number_of_classes`
/// in `star/private/diffusion.f90:1924-1938`).
///
/// Each `class_name` entry follows `'c_' // trim(chem_isos% name(ci))`
/// truncated to Fortran `character(len=8)`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if any `chem_id[i]` is missing from
/// [`NuclideCatalog::builtin_ref`] (`#169`).
pub fn get_max_number_of_classes(
    chem_id: &[usize],
) -> Result<(Vec<usize>, Vec<usize>, Vec<String>), StarError> {
    let catalog = NuclideCatalog::builtin_ref();
    let species = chem_id.len();
    let mut class = Vec::with_capacity(species);
    let mut class_chem_id = Vec::with_capacity(species);
    let mut class_name = Vec::with_capacity(species);
    for (i, &cid) in chem_id.iter().enumerate() {
        let iso = catalog.get_by_id(cid).ok_or_else(|| {
            StarError::InvalidInput(format!(
                "get_max_number_of_classes: invalid chem_id {cid} \
                 (star/private/diffusion.f90:1934; #169)"
            ))
        })?;
        class_name.push(format_char8_class_name(&iso.name));
        class.push(i);
        class_chem_id.push(cid);
    }
    Ok((class, class_chem_id, class_name))
}

/// Maps isotopes to `nc` diffusion classes by `A < class_A_cutoff(j)` and
/// formats class names (`get_diffusion_classes` in
/// `star/private/diffusion.f90:1941-1965`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `nc == 0`, slices are too short, or
/// any `chem_id` / `class_chem_id` entry is missing from
/// [`NuclideCatalog::builtin_ref`] (`#169`).
pub fn get_diffusion_classes(
    nc: usize,
    chem_id: &[usize],
    class_chem_id: &[usize],
    class_a_cutoff: &[f64],
) -> Result<(Vec<usize>, Vec<String>), StarError> {
    if nc == 0 {
        return Err(StarError::InvalidInput(String::from(
            "get_diffusion_classes: nc must be > 0 \
             (star/private/diffusion.f90:1941-1965; #169)",
        )));
    }
    if class_chem_id.len() < nc || class_a_cutoff.len() < nc - 1 {
        return Err(StarError::InvalidInput(format!(
            "get_diffusion_classes: class slice shorter than nc={nc} \
             (star/private/diffusion.f90:1941-1965; #169)"
        )));
    }
    let catalog = NuclideCatalog::builtin_ref();
    let mut class = vec![nc - 1; chem_id.len()];
    for (i, &cid) in chem_id.iter().enumerate() {
        let iso = catalog.get_by_id(cid).ok_or_else(|| {
            StarError::InvalidInput(format!(
                "get_diffusion_classes: invalid chem_id {cid} \
                 (star/private/diffusion.f90:1953; #169)"
            ))
        })?;
        #[allow(clippy::cast_precision_loss)]
        let a = iso.z_plus_n as f64;
        for (j, &cutoff) in class_a_cutoff.iter().take(nc - 1).enumerate() {
            if a < cutoff {
                class[i] = j;
                break;
            }
        }
    }
    let mut class_name = Vec::with_capacity(nc);
    for &cid in &class_chem_id[..nc] {
        let iso = catalog.get_by_id(cid).ok_or_else(|| {
            StarError::InvalidInput(format!(
                "get_diffusion_classes: invalid class_chem_id {cid} \
                 (star/private/diffusion.f90:1963; #169)"
            ))
        })?;
        class_name.push(format_char8_class_name(&iso.name));
    }
    Ok((class, class_name))
}

/// Borrowed slice view of an OP mono master grid (either the full loaded
/// `(17, 1648, 10000)` [`MasterGrid`] or a synthetic grid for smoke tests).
#[derive(Debug, Clone, Copy)]
pub struct MombargMasterView<'a> {
    /// Number of temperature/density grid points (`1648` upstream).
    pub np: usize,
    /// Number of frequency points (`10000` upstream).
    pub nptot: usize,
    /// Temperature grid index `ite(1:np)`.
    pub ite: &'a [i32],
    /// Electron-density grid index `jne(1:np)`.
    pub jne: &'a [i32],
    /// Electrons per atom `epatom(1:17, 1:np)`, column-major.
    pub epatom: &'a [f64],
    /// Element atomic masses `amamu(1:17)` ($\mathrm{amu}$).
    pub amamu: &'a [f64],
    /// Monochromatic cross sections `sig(1:17, 1:np, 1:nptot)`, column-major.
    pub sig: &'a [f64],
    /// Radiative acceleration kernel `eumesh(1:17, 1:np, 1:nptot)`,
    /// column-major.
    pub eumesh: &'a [f64],
}

impl<'a> MombargMasterView<'a> {
    /// Builds a view from a loaded [`MasterGrid`].
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] if `grid.dims()` does not match
    /// `nel == 17` or has `np == 0` / `nptot < 2`.
    pub fn from_master_grid(grid: &'a MasterGrid) -> Result<Self, StarError> {
        let (nel, np, nptot) = grid.dims();
        if nel != NEL || np == 0 || nptot < 2 {
            return Err(StarError::InvalidInput(format!(
                "Mombarg master grid invalid dims ({nel}, {np}, {nptot})"
            )));
        }
        Ok(Self {
            np,
            nptot,
            ite: grid.ite(),
            jne: grid.jne(),
            epatom: grid.epatom_flat(),
            amamu: grid.amamu(),
            sig: grid.sig_flat(),
            eumesh: grid.eumesh_flat(),
        })
    }
}

/// Precomputed Mombarg gamma-grid cache mirroring module-level state in
/// `star/private/diffusion_procs.f90:36-38` and `kap/public/kap_lib.f90:35-39`.
#[derive(Debug, Clone)]
pub struct MombargGradCache {
    /// Number of OP grid points (`1648` upstream).
    pub np: usize,
    /// Mirrors `initialize_gamma_grid` (`diffusion_procs.f90:38`).
    pub initialize_gamma_grid: bool,
    /// Cached number-fraction mixtures `fk_gam_old(2, 17)`.
    pub fk_gam_old: [[f64; NEL]; NGP],
    /// Cached mixtures passed to `call_compute_gamma_grid_mombarg`
    /// (`fk_grad_pcg(2, 17)`).
    pub fk_grad_pcg: [[f64; NEL]; NGP],
    /// Cached $\log_{10}\gamma_k$ (`lgamm_pcg(2, 17, np)`, row-major per grid
    /// `[grid][ke * np + i]`).
    pub lgamm_pcg: [Vec<f64>; NGP],
    /// Cached $\log_{10}\kappa_{\mathrm{Ross}}$ (`lkap_face_pcg(2, np)`).
    pub lkap_face_pcg: [Vec<f64>; NGP],
    /// Cached $\log_{10} T$ (`logT_pcg(2, np)`).
    pub log_t_pcg: [Vec<f64>; NGP],
    /// Cached $\log_{10} \rho$ (`logRho_pcg(2, np)`).
    pub log_rho_pcg: [Vec<f64>; NGP],
}

impl Default for MombargGradCache {
    fn default() -> Self {
        Self::new(NP)
    }
}

impl MombargGradCache {
    /// Allocates a fresh gamma-grid cache for `np` OP points with
    /// `initialize_gamma_grid = true` (`diffusion_procs.f90:36-38`).
    #[must_use]
    pub fn new(np: usize) -> Self {
        Self {
            np,
            initialize_gamma_grid: true,
            fk_gam_old: [[0.0; NEL]; NGP],
            fk_grad_pcg: [[0.0; NEL]; NGP],
            lgamm_pcg: [vec![0.0; NEL * np], vec![0.0; NEL * np]],
            lkap_face_pcg: [vec![0.0; np], vec![0.0; np]],
            log_t_pcg: [vec![0.0; np], vec![0.0; np]],
            log_rho_pcg: [vec![0.0; np], vec![0.0; np]],
        }
    }
}

/// Inputs required by [`calc_g_rad_mombarg`] beyond face geometry arrays
/// (`star/private/diffusion_procs.f90:1214-1235`).
#[derive(Debug, Clone, Copy)]
pub struct RadAccelMombarg<'a> {
    /// Number of network species (`s% species`).
    pub species: usize,
    /// Network isotope IDs `s% chem_id(1:species)`.
    pub chem_id: &'a [usize],
    /// Cell mass fractions `s% xa(1:species, 1:nz)`, zone-major
    /// (`[k * species + i]`).
    pub xa: &'a [f64],
    /// Class mass fractions `X(1:m, 1:nz)`, zone-major (`[k * m + j]`).
    pub x: &'a [f64],
    /// Class atomic masses `A(1:m)`.
    pub a: &'a [f64],
    /// Class atomic numbers `chem_isos% Z(class_chem_id(1:nc))`.
    pub class_z: &'a [usize],
    /// Face luminosities `s% L(1:nz)` ($\mathrm{erg\,s^{-1}}$).
    pub l_face: &'a [f64],
    /// `diffusion_min_T_for_radaccel` ($\mathrm{K}$).
    pub min_t_for_radaccel: f64,
    /// `diffusion_min_Z_for_radaccel`.
    pub min_z_for_radaccel: isize,
    /// `diffusion_max_Z_for_radaccel`.
    pub max_z_for_radaccel: isize,
}

fn dot_nel(a: &[f64; NEL], b: &[f64]) -> f64 {
    let mut s = 0.0_f64;
    for (x, y) in a.iter().zip(b) {
        s += x * y;
    }
    s
}

fn compute_fk_17(
    catalog: &NuclideCatalog,
    chem_id: &[usize],
    mut accum_species: impl FnMut(usize, f64) -> f64,
) -> Result<[f64; NEL], StarError> {
    let mut fk = [0.0_f64; NEL];
    for (i, &cid) in chem_id.iter().enumerate() {
        let iso = catalog.get_by_id(cid).ok_or_else(|| {
            StarError::InvalidInput(format!(
                "calc_g_rad_mombarg: invalid chem_id {cid} \
                 (diffusion_procs.f90:1282; #169)"
            ))
        })?;
        let e_name = iso.name.trim();
        if let Some(idx) = OP_ELEMENT_NAMES.iter().position(|&n| n == e_name) {
            fk[idx] = accum_species(i, iso.w);
        }
    }
    let sum_fk: f64 = fk.iter().sum();
    for val in &mut fk {
        *val /= sum_fk;
    }
    Ok(fk)
}

fn maxval_skip_nan(vals: &[f64; NEL]) -> f64 {
    let mut best: Option<f64> = None;
    for &v in vals {
        if v.is_nan() {
            continue;
        }
        best = Some(match best {
            Some(b) if v <= b => b,
            _ => v,
        });
    }
    best.unwrap_or(-f64::MAX)
}

fn minloc_slice(a: &[f64]) -> usize {
    let mut best: Option<(usize, f64)> = None;
    for (i, &v) in a.iter().enumerate() {
        if v.is_nan() {
            continue;
        }
        match best {
            Some((_, b)) if v >= b => {}
            _ => best = Some((i, v)),
        }
    }
    best.map_or(0, |(i, _)| i)
}

#[allow(clippy::cast_possible_truncation)]
fn compute_gamma_grid_internal(
    master: &MombargMasterView<'_>,
    fk: &[f64; NEL],
    lgamm_pcg: &mut [f64],
    lkap_face_pcg: &mut [f64],
    log_t_pcg: &mut [f64],
    log_rho_pcg: &mut [f64],
) -> Result<(), StarError> {
    let np = master.np;
    let nptot = master.nptot;
    let dv = DIFF_V / (nptot as f64);

    let epa_mix_cell: Vec<f64> = (0..np)
        .map(|i| dot_nel(fk, &master.epatom[i * NEL..(i + 1) * NEL]))
        .collect();
    let amu_mix_cell = dot_nel(fk, master.amamu);
    let w_h1 = NuclideCatalog::builtin_ref()
        .get_by_name("h1")
        .map(|e| e.w)
        .ok_or_else(|| {
            StarError::InvalidInput(String::from("chem_isos has no h1 entry"))
        })?;
    let m_h = w_h1 * AMU_G;
    let log_amu_mix_cell = libm_log10(amu_mix_cell * m_h);

    let point_results: Vec<(f64, [f64; NEL])> = (0..np)
        .into_par_iter()
        .map(|i| {
            let mut mix = Vec::with_capacity(nptot);
            for m in 0..nptot {
                let off = NEL * (i + np * m);
                mix.push(dot_nel(fk, &master.sig[off..off + NEL]) as f32);
            }
            let mut sig_ross = 0.0_f64;
            for m in 0..(nptot - 1) {
                let s32: f32 = 1.0_f32 / mix[m] + 1.0_f32 / mix[m + 1];
                let sig_int = (f64::from(s32) / 2.0 * dv) as f32;
                sig_ross += f64::from(sig_int);
            }
            let lkap_i =
                LOG10_BOHR_RADIUS_SQR - log_amu_mix_cell - libm_log10(sig_ross);

            // Upstream `op_eval_mombarg.f90:393-409` loops `ke = 3..nel`
            // (0-based `2..NEL`); elements 0..2 are floor-clamped safely
            // without reading uninitialized memory (#169).
            let mut lgam_i = [-29.0_f64; NEL];
            for ke in 2..NEL {
                let mut gam = 0.0_f64;
                for m in 0..(nptot - 1) {
                    let off0 = ke + NEL * (i + np * m);
                    let off1 = ke + NEL * (i + np * (m + 1));
                    gam += master.eumesh[off0] / f64::from(mix[m])
                        + master.eumesh[off1] / f64::from(mix[m + 1]);
                }
                let mut gamma_k = gam / 2.0 * dv;
                if gamma_k < 0.0 {
                    gamma_k = 10.0e-30;
                }
                lgam_i[ke] = libm_log10(gamma_k);
            }
            (lkap_i, lgam_i)
        })
        .collect();

    let log_amu = libm_log10(amu_mix_cell);
    for i in 0..np {
        log_t_pcg[i] = 0.025 * f64::from(master.ite[i]);
        log_rho_pcg[i] = 0.25 * f64::from(master.jne[i]) + log_amu
            - libm_log10(epa_mix_cell[i])
            - LOG_NA;
        let (lkap_i, lgam_i) = point_results[i];
        lkap_face_pcg[i] = lkap_i;
        for ke in 0..NEL {
            lgamm_pcg[ke * np + i] = lgam_i[ke];
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments, clippy::similar_names)]
fn compute_grad_fast_internal(
    k: usize,
    fk: &[f64; NEL],
    log_t_face: f64,
    log_rho_face: f64,
    l: f64,
    r: f64,
    master: &MombargMasterView<'_>,
    log_t_pcg: &[f64],
    log_rho_pcg: &[f64],
    lgamm_pcg: &[f64],
    lkap_face_pcg: &[f64],
) -> Result<[f64; NEL], StarError> {
    const ITE_STEP: i32 = 2;
    const JNE_STEP: i32 = 2;
    let np = master.np;
    let amu_mix_cell = dot_nel(fk, master.amamu);

    let delta: Vec<f64> = log_rho_pcg
        .iter()
        .zip(log_t_pcg)
        .map(|(&rho_p, &t_p)| {
            ((rho_p - log_rho_face) * (rho_p - log_rho_face) / 0.25
                + (t_p - log_t_face) * (t_p - log_t_face) / 0.025)
                .sqrt()
        })
        .collect();
    let d_idx = minloc_slice(&delta);
    let ite_min = master.ite[d_idx];
    let jne_min = master.jne[d_idx];
    let log_t_min = log_t_pcg[d_idx];
    let log_rho_min = log_rho_pcg[d_idx];

    let (ii_min, jj_min): (i32, i32) =
        if log_t_min <= log_t_face && log_rho_min <= log_rho_face {
            (2, 2)
        } else if log_t_min < log_t_face && log_rho_min > log_rho_face {
            (2, 3)
        } else if log_t_min > log_t_face && log_rho_min < log_rho_face {
            (3, 2)
        } else if log_t_min > log_t_face && log_rho_min > log_rho_face {
            (3, 3)
        } else {
            return Err(StarError::InvalidInput(format!(
                "compute_grad_fast: no ii_min/jj_min branch matched at k={} \
             (logT_min={log_t_min}, logRho_min={log_rho_min}, \
              logT_face={log_t_face}, logRho_face={log_rho_face}; #169, #903)",
                k + 1
            )));
        };

    let mut log_t_grid = [[0.0_f64; 4]; 4];
    let mut log_rho_grid = [[0.0_f64; 4]; 4];
    let mut i_grid = [[0_usize; 4]; 4];
    let mut ever_set = [[false; 4]; 4];

    let mut offset1: i32 = 0;
    let mut offset2: i32 = 0;
    let mut tries: i32 = 0;
    let mut retry = true;

    while retry {
        let mut missing = [[1_i32; 4]; 4];
        retry = false;
        for jj in 1..=4_i32 {
            for ii in 1..=4_i32 {
                let dite = (ii - ii_min + offset1) * ITE_STEP;
                let djne = (jj - jj_min + offset2) * JNE_STEP;
                let a = usize::try_from(ii - 1).unwrap_or(0);
                let b = usize::try_from(jj - 1).unwrap_or(0);
                for i in 0..np {
                    if master.ite[i] == ite_min + dite
                        && master.jne[i] == jne_min + djne
                    {
                        log_t_grid[a][b] = log_t_pcg[i];
                        log_rho_grid[a][b] = log_rho_pcg[i];
                        i_grid[a][b] = i;
                        ever_set[a][b] = true;
                        missing[a][b] = 0;
                    }
                }
            }
        }

        let box_zero = |i0: usize, i1: usize, j0: usize, j1: usize| -> bool {
            let mut s = 0_i32;
            for row in &missing[i0..=i1] {
                for &v in &row[j0..=j1] {
                    s += v;
                }
            }
            s == 0
        };
        let total_missing: i32 = missing.iter().flat_map(|r| r.iter()).sum();

        if total_missing > 0 {
            retry = true;
            if box_zero(1, 3, 0, 2) {
                offset1 += 1;
                offset2 -= 1;
            } else if box_zero(0, 2, 0, 2) {
                offset1 -= 1;
                offset2 -= 1;
            } else if box_zero(1, 3, 1, 3) {
                offset1 += 1;
                offset2 += 1;
            } else if box_zero(0, 2, 1, 3) {
                offset1 -= 1;
                offset2 += 1;
            } else if ii_min == 3 && jj_min == 2 {
                offset1 += 2;
                offset2 -= 2;
            } else if ii_min == 2 && jj_min == 3 {
                offset1 -= 2;
                offset2 += 2;
            } else if ii_min == 2 && jj_min == 2 {
                offset1 -= 2;
                offset2 -= 2;
            } else if ii_min == 3 && jj_min == 3 {
                offset1 += 2;
                offset2 -= 1;
            }
        }

        if tries > 2 {
            let difficult =
                (ite_min == 226 && jne_min == 90 && ii_min == 2 && jj_min == 3)
                    || (ite_min == 226
                        && jne_min == 88
                        && ii_min == 2
                        && jj_min == 2)
                    || (ite_min == 230
                        && jne_min == 88
                        && ii_min == 3
                        && jj_min == 2)
                    || (ite_min == 230
                        && jne_min == 90
                        && ii_min == 3
                        && jj_min == 3);
            if difficult {
                for jj in 1..=4_i32 {
                    for ii in 1..=4_i32 {
                        let dite = (ii - ii_min) * 2 * ITE_STEP;
                        let djne = (jj - jj_min - 1) * JNE_STEP;
                        let a = usize::try_from(ii - 1).unwrap_or(0);
                        let b = usize::try_from(jj - 1).unwrap_or(0);
                        for i in 0..np {
                            if master.ite[i] == ite_min + dite
                                && master.jne[i] == jne_min + djne
                            {
                                log_t_grid[a][b] = log_t_pcg[i];
                                log_rho_grid[a][b] = log_rho_pcg[i];
                                i_grid[a][b] = i;
                                ever_set[a][b] = true;
                            }
                        }
                    }
                }
                retry = false;
            } else {
                return Err(StarError::InvalidInput(format!(
                    "Cannot find points for interpolation compute_grad_fast \
                     (diffusion_procs.f90:1450; k={}, ite_min={ite_min}, \
                      jne_min={jne_min}, logT_face={log_t_face}, \
                      logRho_face={log_rho_face})",
                    k + 1
                )));
            }
        }
        tries += 1;
    }

    if !ever_set.iter().flatten().all(|&ok| ok) {
        return Err(StarError::InvalidInput(format!(
            "compute_grad_fast: difficult-point stencil entry unset at k={} \
             (#169, #909)",
            k + 1
        )));
    }

    let mut rossl_it = Interpolator::new();
    for jj in 0..4 {
        for ii in 0..4 {
            let ik = i_grid[ii][jj];
            rossl_it
                .add_point(
                    log_t_grid[ii][jj],
                    log_rho_grid[ii][jj],
                    lkap_face_pcg[ik],
                )
                .map_err(|e| StarError::InvalidInput(e.to_string()))?;
        }
    }
    let lkap_ross_cell = rossl_it
        .evaluate(log_t_face, log_rho_face)
        .map_err(|e| StarError::InvalidInput(e.to_string()))?;

    let mut lgamm_cell = [-30.0_f64; NEL];
    for ke in 2..NEL {
        let mut it = Interpolator::new();
        for jj in 0..4 {
            for ii in 0..4 {
                let ik = i_grid[ii][jj];
                it.add_point(
                    log_t_grid[ii][jj],
                    log_rho_grid[ii][jj],
                    lgamm_pcg[ke * np + ik],
                )
                .map_err(|e| StarError::InvalidInput(e.to_string()))?;
            }
        }
        lgamm_cell[ke] = it
            .evaluate(log_t_face, log_rho_face)
            .map_err(|e| StarError::InvalidInput(e.to_string()))?;
    }

    let flux = l / (4.0 * PI * r * r);
    let sf =
        lkap_ross_cell - LOG_C + libm_log10(flux) + libm_log10(amu_mix_cell);
    let mut lgrad_cell = [0.0_f64; NEL];
    for ke in 0..NEL {
        lgrad_cell[ke] = sf + lgamm_cell[ke] - libm_log10(master.amamu[ke]);
    }
    lgrad_cell[0] = -30.0;
    lgrad_cell[1] = -30.0;
    Ok(lgrad_cell)
}

#[allow(clippy::too_many_arguments)]
fn call_compute_grad_mombarg_internal(
    k: usize,
    j_1b: i32,
    blend: f64,
    t_face: f64,
    rho_face: f64,
    l: f64,
    r: f64,
    master: &MombargMasterView<'_>,
    cache: &MombargGradCache,
) -> Result<[f64; NEL], StarError> {
    let log_t_face = libm_log10(t_face);
    let log_rho_face = libm_log10(rho_face);
    if j_1b == -1 {
        let lgrad1 = compute_grad_fast_internal(
            k,
            &cache.fk_grad_pcg[0],
            log_t_face,
            log_rho_face,
            l,
            r,
            master,
            &cache.log_t_pcg[0],
            &cache.log_rho_pcg[0],
            &cache.lgamm_pcg[0],
            &cache.lkap_face_pcg[0],
        )?;
        let lgrad2 = compute_grad_fast_internal(
            k,
            &cache.fk_grad_pcg[1],
            log_t_face,
            log_rho_face,
            l,
            r,
            master,
            &cache.log_t_pcg[1],
            &cache.log_rho_pcg[1],
            &cache.lgamm_pcg[1],
            &cache.lkap_face_pcg[1],
        )?;
        let mut lgrad = [0.0_f64; NEL];
        for ke in 0..NEL {
            lgrad[ke] = lgrad1[ke] * blend + lgrad2[ke] * (1.0 - blend);
        }
        Ok(lgrad)
    } else {
        let gi = usize::try_from(j_1b - 1).map_err(|_| {
            StarError::InvalidInput(format!(
                "call_compute_grad_mombarg: invalid grid selector j={j_1b}"
            ))
        })?;
        if gi >= NGP {
            return Err(StarError::InvalidInput(format!(
                "call_compute_grad_mombarg: grid selector j={j_1b} >= {NGP}"
            )));
        }
        compute_grad_fast_internal(
            k,
            &cache.fk_grad_pcg[gi],
            log_t_face,
            log_rho_face,
            l,
            r,
            master,
            &cache.log_t_pcg[gi],
            &cache.log_rho_pcg[gi],
            &cache.lgamm_pcg[gi],
            &cache.lkap_face_pcg[gi],
        )
    }
}

/// Evaluates Mombarg radiative accelerations for all faces `nzlo+1..=kmax`
/// (0-based) (`calc_g_rad_mombarg` in
/// `star/private/diffusion_procs.f90:1214-1374`).
///
/// Upstream hazards tracked under `#169` / `#287` / `#929` / `#1307`:
/// - When `kmax <= nzlo + 1` (`k2 <= k1` in the `ngp = 2` partition), upstream
///   divides by `(k2 - k1) <= 0`; SPYRES fails explicitly with
///   [`StarError::InvalidInput`].
/// - Before `initialize_gamma_grid` turns `false`, upstream evaluates `delta`
///   against zeroed `fk_gam_old`; SPYRES skips reading `fk_gam_old` until
///   initialized, then reproduces Fortran `MAXVAL` NaN-skipping on absent
///   species (`0/0`).
/// - Faces below `min_t_for_radaccel` zero `rad_accel_face` and leave
///   `log10_g_rad` marked with `LOG10_G_RAD_UNSET_BITS` (`#929`, `#1307`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] on invalid dimensions, `k2 <= k1`
/// partition collapse (`#169`, `#1307`), invalid nuclide IDs, or interpolation
/// failures from [`set1_g_rad_mombarg`].
#[allow(clippy::too_many_arguments)]
pub fn calc_g_rad_mombarg(
    nz: usize,
    nzlo: usize,
    nzhi: usize,
    nc: usize,
    m: usize,
    kmax: usize,
    rad: &RadAccelMombarg<'_>,
    rho_face: &[f64],
    r_face: &[f64],
    t_face: &[f64],
    alfa_face: &[f64],
    master: &MombargMasterView<'_>,
    cache: &mut MombargGradCache,
    log10_g_rad: &mut [f64],
    g_rad: &mut [f64],
    rad_accel_face: &mut [f64],
) -> Result<(), StarError> {
    if nz == 0 || nzhi >= nz || kmax > nzhi || nzlo + 1 >= nz {
        return Err(StarError::InvalidInput(format!(
            "calc_g_rad_mombarg: invalid zone bounds \
             (nz={nz}, nzlo={nzlo}, nzhi={nzhi}, kmax={kmax}; #169, #287)"
        )));
    }
    if cache.np != master.np {
        return Err(StarError::InvalidInput(format!(
            "calc_g_rad_mombarg: cache np={} != master np={}",
            cache.np, master.np
        )));
    }
    let nzlo_1b = isize::try_from(nzlo + 1).map_err(|_| {
        StarError::InvalidInput(String::from(
            "calc_g_rad_mombarg: nzlo overflow",
        ))
    })?;
    let kmax_1b = isize::try_from(kmax + 1).map_err(|_| {
        StarError::InvalidInput(String::from(
            "calc_g_rad_mombarg: kmax overflow",
        ))
    })?;

    let mut blend_fac = [0.0_f64; 31];
    for (idx, slot) in blend_fac.iter_mut().enumerate() {
        let i_1b = i32::try_from(idx + 1).unwrap_or(31);
        *slot = 1.0 - f64::from(i_1b) / 31.0;
    }

    for k in (kmax + 1)..=nzhi {
        for i in 0..nc {
            g_rad[k * nc + i] = 0.0;
            log10_g_rad[k * nc + i] = 1.0;
        }
    }
    for i in 0..nc {
        g_rad[nzlo * nc + i] = 0.0;
        log10_g_rad[nzlo * nc + i] = 1.0;
    }

    let iz: Vec<i32> = rad
        .class_z
        .iter()
        .map(|&z| i32::try_from(z).unwrap_or(i32::MAX))
        .collect();
    let iz_rad_count = iz
        .iter()
        .filter(|&&z| {
            let zs = z as isize;
            zs >= rad.min_z_for_radaccel && zs <= rad.max_z_for_radaccel
        })
        .count();

    let catalog = NuclideCatalog::builtin_ref();
    let ngp_i = isize::try_from(NGP).unwrap_or(2);
    let span = kmax_1b - (nzlo_1b + 1);
    for j in 0..NGP {
        let j_1b = isize::try_from(j + 1).unwrap_or(1);
        let k1_1b = span / ngp_i * (j_1b - 1) + (nzlo_1b + 1);
        let k2_1b = if j + 1 == NGP {
            kmax_1b
        } else {
            span / ngp_i * j_1b + nzlo_1b
        };
        if k2_1b <= k1_1b {
            return Err(StarError::InvalidInput(format!(
                "calc_g_rad_mombarg: gamma-grid partition k2={k2_1b} <= \
                 k1={k1_1b} divides by (k2 - k1) <= 0 \
                 (diffusion_procs.f90:1283-1299; #169, #1307)"
            )));
        }
        let k1_0 = usize::try_from(k1_1b - 1).unwrap_or(0);
        let k2_0 = usize::try_from(k2_1b - 1).unwrap_or(0);
        #[allow(clippy::cast_precision_loss)]
        let denom_k = (k2_1b - k1_1b) as f64;
        let fk = compute_fk_17(catalog, rad.chem_id, |sp_i, w| {
            let sum_xa: f64 = (k1_0..=k2_0)
                .map(|kk| rad.xa[kk * rad.species + sp_i])
                .sum();
            sum_xa / (w * denom_k)
        })?;

        let need_recompute = if cache.initialize_gamma_grid {
            true
        } else {
            let mut diffs = [0.0_f64; NEL];
            for e in 0..NEL {
                diffs[e] = (fk[e] - cache.fk_gam_old[j][e]).abs()
                    / cache.fk_gam_old[j][e];
            }
            maxval_skip_nan(&diffs) > 1.0e-4
        };

        if cache.initialize_gamma_grid || need_recompute {
            cache.fk_grad_pcg[j] = fk;
            compute_gamma_grid_internal(
                master,
                &fk,
                &mut cache.lgamm_pcg[j],
                &mut cache.lkap_face_pcg[j],
                &mut cache.log_t_pcg[j],
                &mut cache.log_rho_pcg[j],
            )?;
            cache.fk_gam_old[j] = fk;
            if cache.initialize_gamma_grid && j + 1 == NGP {
                cache.initialize_gamma_grid = false;
            }
        }
    }

    let split_1b = span / ngp_i + (nzlo_1b + 1);
    let faces: Vec<usize> = ((nzlo + 1)..=kmax).collect();
    let results: Vec<Result<Option<Set1>, StarError>> = faces
        .par_iter()
        .map(|&k| {
            if t_face[k] < rad.min_t_for_radaccel {
                return Ok(None);
            }
            let alfa = alfa_face[k];
            let beta = 1.0 - alfa;
            let x_face: Vec<f64> = (0..nc)
                .map(|j| {
                    alfa * rad.x[k * m + j] + beta * rad.x[(k - 1) * m + j]
                })
                .collect();
            let k_1b = isize::try_from(k + 1).unwrap_or(0);
            let dk = k_1b - split_1b;
            let (j_1b, blend) = if dk.abs() <= 15 {
                let b_idx = usize::try_from(dk + 15).unwrap_or(15);
                (-1_i32, blend_fac[b_idx])
            } else if k_1b < split_1b {
                (1_i32, 0.0)
            } else {
                (2_i32, 0.0)
            };
            set1_g_rad_mombarg(
                k,
                nc,
                j_1b,
                blend,
                &iz,
                iz_rad_count,
                t_face[k],
                rho_face[k],
                rad.l_face[k],
                r_face[k],
                rad.a,
                &x_face,
                rad.species,
                rad.chem_id,
                rad.xa,
                master,
                cache,
            )
            .map(Some)
        })
        .collect();

    for (&k, res) in faces.iter().zip(results) {
        match res? {
            None => {
                for j in 0..nc {
                    rad_accel_face[k * m + j] = 0.0;
                    log10_g_rad[k * nc + j] =
                        f64::from_bits(LOG10_G_RAD_UNSET_BITS);
                }
                if nc < m {
                    rad_accel_face[k * m + nc] = 0.0;
                }
            }
            Some(r) => {
                for j in 0..nc {
                    log10_g_rad[k * nc + j] = r.log10_g_rad[j];
                    g_rad[k * nc + j] = r.g_rad[j];
                    rad_accel_face[k * m + j] = r.g_rad[j];
                }
                if nc < m {
                    rad_accel_face[k * m + nc] = 0.0;
                }
            }
        }
    }

    for j in 0..m {
        rad_accel_face[nzlo * m + j] = rad_accel_face[(nzlo + 1) * m + j];
    }
    Ok(())
}

/// Evaluates Mombarg radiative accelerations at a single face `k` (`0`-based)
/// (`set1_g_rad_mombarg` in `star/private/diffusion_procs.f90:1377-1462`).
///
/// Unused signature inputs retained for upstream signature fidelity (`nc`,
/// `kk`, `A`, `X`) mirror `diffusion_procs.f90:1378-1389`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `xa` is short, any `chem_id` is
/// invalid, or `compute_grad_fast` fails (`diffusion_procs.f90:1450`).
#[allow(clippy::too_many_arguments)]
pub fn set1_g_rad_mombarg(
    k: usize,
    nc: usize,
    j_1b: i32,
    blend: f64,
    iz: &[i32],
    _kk: usize,
    t: f64,
    rho: f64,
    l: f64,
    r: f64,
    _a: &[f64],
    _x_face: &[f64],
    species: usize,
    chem_id: &[usize],
    xa: &[f64],
    master: &MombargMasterView<'_>,
    cache: &MombargGradCache,
) -> Result<Set1, StarError> {
    if xa.len() < (k + 1) * species {
        return Err(StarError::InvalidInput(format!(
            "set1_g_rad_mombarg: xa length {} < (k+1)*species={} \
             (diffusion_procs.f90:1414; #169)",
            xa.len(),
            (k + 1) * species
        )));
    }
    let catalog = NuclideCatalog::builtin_ref();
    // Upstream `:1411-1435` computes cell `k`'s normalized `fk` and passes it
    // to `call_compute_grad_mombarg`, where `compute_grad_fast` uses the
    // precomputed grid's `fk_grad_pcg` (`kap/public/kap_lib.f90:732-748`).
    let _fk =
        compute_fk_17(catalog, chem_id, |sp_i, w| xa[k * species + sp_i] / w)?;

    let lgrad = call_compute_grad_mombarg_internal(
        k, j_1b, blend, t, rho, l, r, master, cache,
    )?;

    let mut g_rad = vec![0.0_f64; nc];
    let mut log10_g_rad = vec![1.0_f64; nc];
    for (ii, &z_rad) in IZ_RAD2.iter().enumerate() {
        for i in 0..nc {
            if iz[i] == z_rad {
                log10_g_rad[i] = lgrad[ii];
                g_rad[i] = exp10(lgrad[ii]);
                break;
            }
        }
    }
    Ok(Set1 {
        log10_g_rad,
        g_rad,
        message: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_master_grid(
    ) -> (Vec<i32>, Vec<i32>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        // 5x5 (ite, jne) grid with step 2 around logT ~ 5.0, logNe ~ 20.0.
        let np = 25_usize;
        let nptot = 4_usize;
        let mut ite = Vec::with_capacity(np);
        let mut jne = Vec::with_capacity(np);
        for jj in 0..5_i32 {
            for ii in 0..5_i32 {
                ite.push(196 + 2 * ii);
                jne.push(76 + 2 * jj);
            }
        }
        let epatom = vec![1.0_f64; NEL * np];
        let mut amamu = vec![16.0_f64; NEL];
        amamu[0] = 1.008;
        amamu[1] = 4.0026;
        let sig = vec![1.0e-18_f64; NEL * np * nptot];
        let eumesh = vec![1.0e-19_f64; NEL * np * nptot];
        (ite, jne, epatom, amamu, sig, eumesh)
    }

    #[test]
    fn smoke_diffusion_class_builders() {
        let cat = NuclideCatalog::builtin_ref();
        let h1 = cat.get_by_name("h1").unwrap().chem_id;
        let he4 = cat.get_by_name("he4").unwrap().chem_id;
        let c12 = cat.get_by_name("c12").unwrap().chem_id;
        let o16 = cat.get_by_name("o16").unwrap().chem_id;
        let fe56 = cat.get_by_name("fe56").unwrap().chem_id;
        let chem = [h1, he4, c12, o16, fe56];

        let (cls4, ids4, names4) = get_min_number_of_classes(&chem).unwrap();
        assert_eq!(cls4, vec![0, 1, 2, 2, 3]);
        assert_eq!(ids4, [h1, he4, o16, fe56]);
        assert_eq!(names4, ["c_h", "c_he", "c_o", "c_fe"]);

        let (cls_max, ids_max, names_max) =
            get_max_number_of_classes(&chem).unwrap();
        assert_eq!(cls_max, vec![0, 1, 2, 3, 4]);
        assert_eq!(ids_max, chem);
        assert_eq!(names_max, ["c_h1", "c_he4", "c_c12", "c_o16", "c_fe56"]);

        let cutoffs = [2.0, 6.0, 14.0, 20.0];
        let (cls_cut, names_cut) =
            get_diffusion_classes(5, &chem, &chem, &cutoffs).unwrap();
        assert_eq!(cls_cut, vec![0, 1, 2, 3, 4]);
        assert_eq!(names_cut[0], "c_h1");
    }

    #[test]
    fn smoke_calc_g_rad_mombarg_and_set1_g_rad_mombarg() {
        let cat = NuclideCatalog::builtin_ref();
        let h1 = cat.get_by_name("h1").unwrap().chem_id;
        let he4 = cat.get_by_name("he4").unwrap().chem_id;
        let o16 = cat.get_by_name("o16").unwrap().chem_id;
        let chem_id = [h1, he4, o16];

        let (ite, jne, epatom, amamu, sig, eumesh) = synthetic_master_grid();
        let master = MombargMasterView {
            np: 25,
            nptot: 4,
            ite: &ite,
            jne: &jne,
            epatom: &epatom,
            amamu: &amamu,
            sig: &sig,
            eumesh: &eumesh,
        };
        let mut cache = MombargGradCache::new(25);

        let nz = 10_usize;
        let nc = 3_usize;
        let m = 4_usize;
        let mut xa = vec![0.0_f64; nz * 3];
        let mut x = vec![0.0_f64; nz * m];
        for k in 0..nz {
            xa[k * 3] = 0.7;
            xa[k * 3 + 1] = 0.28;
            xa[k * 3 + 2] = 0.02;
            x[k * m] = 0.7;
            x[k * m + 1] = 0.28;
            x[k * m + 2] = 0.02;
        }
        let a = [1.008, 4.0026, 16.0, 56.0];
        let class_z = [1_usize, 2, 8];
        let l_face = vec![4.0e33; nz];
        let r_face = vec![7.0e10; nz];
        let t_face = vec![1.05e5; nz];
        // Choose rho strictly between jne=80 (-3.665) and jne=82 (-3.165).
        let rho_face = vec![3.0e-4; nz];
        let alfa_face = vec![0.5; nz];

        let rad = RadAccelMombarg {
            species: 3,
            chem_id: &chem_id,
            xa: &xa,
            x: &x,
            a: &a,
            class_z: &class_z,
            l_face: &l_face,
            min_t_for_radaccel: 1.0e4,
            min_z_for_radaccel: 1,
            max_z_for_radaccel: 28,
        };
        let mut log10_g_rad = vec![0.0_f64; nz * nc];
        let mut g_rad = vec![0.0_f64; nz * nc];
        let mut rad_accel_face = vec![0.0_f64; nz * m];

        calc_g_rad_mombarg(
            nz,
            0,
            nz - 1,
            nc,
            m,
            nz - 1,
            &rad,
            &rho_face,
            &r_face,
            &t_face,
            &alfa_face,
            &master,
            &mut cache,
            &mut log10_g_rad,
            &mut g_rad,
            &mut rad_accel_face,
        )
        .unwrap();
        assert!(!cache.initialize_gamma_grid);
        assert!(g_rad[3 * nc + 2].is_finite() && g_rad[3 * nc + 2] > 0.0);
        assert!(log10_g_rad[3 * nc].is_finite());

        // Single-face call and below-min-T unset marker check.
        let one = set1_g_rad_mombarg(
            3,
            nc,
            -1,
            0.5,
            &[1, 2, 8],
            3,
            1.05e5,
            3.0e-4,
            4.0e33,
            7.0e10,
            &a[..3],
            &[0.7, 0.28, 0.02],
            3,
            &chem_id,
            &xa,
            &master,
            &cache,
        )
        .unwrap();
        assert!(one.g_rad[2].is_finite() && one.g_rad[2] > 0.0);

        // Exact logT_face == logT_min with logRho_face < logRho_min triggers
        // the upstream #169 / #903 missing ii_min/jj_min branch loudly.
        assert!(set1_g_rad_mombarg(
            3,
            nc,
            -1,
            0.5,
            &[1, 2, 8],
            3,
            1.0e5,
            2.0e-4,
            4.0e33,
            7.0e10,
            &a[..3],
            &[0.7, 0.28, 0.02],
            3,
            &chem_id,
            &xa,
            &master,
            &cache,
        )
        .is_err());

        let mut t_cold = t_face;
        t_cold[1] = 1.0e3;
        calc_g_rad_mombarg(
            nz,
            0,
            nz - 1,
            nc,
            m,
            nz - 1,
            &rad,
            &rho_face,
            &r_face,
            &t_cold,
            &alfa_face,
            &master,
            &mut cache,
            &mut log10_g_rad,
            &mut g_rad,
            &mut rad_accel_face,
        )
        .unwrap();
        assert_eq!(log10_g_rad[nc].to_bits(), LOG10_G_RAD_UNSET_BITS);
        assert_eq!(rad_accel_face[m + 2], 0.0);
    }
}
