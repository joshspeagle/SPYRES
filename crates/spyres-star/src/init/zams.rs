// SPDX-License-Identifier: GPL-3.0-or-later
//! Zero-Age Main Sequence (ZAMS) model catalog, `interp_q` Lagrangian
//! interpolation, and `load_zams_model` (`star/private/init_model.f90`).

use std::collections::HashMap;
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use spyres_chem::NuclideCatalog;
use spyres_const::{M_SUN, SECYER};

use crate::controls::star_job::resolve_star_mesa_data_dir;
use crate::controls::{StarControls, StarError, StarJobControls};
use crate::state::model::StarModel;

const BUILTIN_ZAMS_BYTES: &[u8] =
    include_bytes!("../../data/zams_z2m2_y28_subset.bin");

static BUILTIN_ZAMS_CATALOG: OnceLock<ZamsCatalog> = OnceLock::new();
static MESA_DIR_ZAMS_CACHE: OnceLock<
    Mutex<HashMap<PathBuf, Arc<ZamsCatalog>>>,
> = OnceLock::new();

/// Rounds a ZAMS model header mass to the 8-decimal catalog index-table value
/// (`star/private/init_model.f90:210, 254, 444-446`).
fn round_zams_index_mass(m_msun: f64) -> f64 {
    format!("{m_msun:.8}").parse::<f64>().unwrap_or(m_msun)
}

/// Single pre-computed ZAMS model entry from `zams_z2m2_y28.data`.
#[derive(Debug, Clone)]
pub struct ZamsEntry {
    /// Model header stellar mass in solar masses ($M_\odot$).
    pub m_msun: f64,
    /// 8-decimal index-table stellar mass in solar masses ($M_\odot$) used by
    /// upstream `get1_zams_model` / `get1_mass` (`star/private/init_model.f90:210, 254, 444-446`).
    pub index_m_msun: f64,
    /// Number of Lagrangian zones (`nz`).
    pub nz: usize,
    /// Number of nuclear species (`species = 8` for `basic.net`).
    pub species: usize,
    /// 1-based `chem_id` indices of species (`len = species`).
    pub chem_id: Vec<usize>,
    /// Cell-centered $\ln(\rho/\mathrm{g\,cm^{-3}})$ (`len = nz`).
    pub lnd: Vec<f64>,
    /// Cell-centered $\ln(T/\mathrm{K})$ (`len = nz`).
    pub ln_t: Vec<f64>,
    /// Face-centered $\ln(R/\mathrm{cm})$ (`len = nz`).
    pub ln_r: Vec<f64>,
    /// Face-centered luminosity $L$ in $\mathrm{erg\,s^{-1}}$ (`len = nz`).
    pub lum: Vec<f64>,
    /// Cell relative mass fraction $\Delta q_k$ (`len = nz`).
    pub dq: Vec<f64>,
    /// Cell species mass fractions `xa[k * species + j]` (`len = nz * species`).
    pub xa: Vec<f64>,
}

/// Catalog of pre-computed ZAMS models sorted by increasing `m_msun`.
#[derive(Debug, Clone)]
pub struct ZamsCatalog {
    /// Initial metal mass fraction $Z$ (`0.02`).
    pub initial_z: f64,
    /// Initial helium mass fraction $Y$ (`0.28`).
    pub initial_y: f64,
    /// Network of the catalog's models, from the file header's `net_name`
    /// (`read_zams_header`, `star/private/init_model.f90:185`).
    pub net_name: String,
    /// Ordered ZAMS model entries.
    pub models: Vec<ZamsEntry>,
}

/// Oldest accepted ZAMS file (`min_when_created`,
/// `star/private/init_model.f90:30`).
const MIN_WHEN_CREATED: i64 = 20_081_212;

/// Quote characters that may delimit a Fortran character value: the
/// apostrophe and the double quote.
const FORTRAN_QUOTES: [char; 2] = ['\u{27}', '\u{22}'];

impl ZamsCatalog {
    /// Returns the built-in $Z = 0.02, Y = 0.28$ ZAMS catalog (`basic.net`,
    /// 8 species: `h1, he3, he4, c12, n14, o16, ne20, mg24`).
    #[must_use]
    pub fn builtin() -> &'static Self {
        BUILTIN_ZAMS_CATALOG.get_or_init(|| {
            Self::from_binary_bytes(BUILTIN_ZAMS_BYTES)
                .expect("valid embedded zams_z2m2_y28_subset.bin")
        })
    }

    /// Parses a binary `MZAM` catalog blob.
    ///
    /// # Errors
    /// Returns [`StarError::IoError`] if the binary header or payload is malformed.
    pub fn from_binary_bytes(bytes: &[u8]) -> Result<Self, StarError> {
        if bytes.len() < 16 || &bytes[0..4] != b"MZAM" {
            return Err(StarError::IoError(String::from(
                "invalid ZAMS binary magic header",
            )));
        }
        let mut pos = 4;
        let read_u32 = |pos: &mut usize| -> Result<usize, StarError> {
            let s = bytes.get(*pos..*pos + 4).ok_or_else(|| {
                StarError::IoError(String::from("EOF reading u32 in ZAMS"))
            })?;
            *pos += 4;
            Ok(u32::from_le_bytes(s.try_into().unwrap()) as usize)
        };
        let read_f64 = |pos: &mut usize| -> Result<f64, StarError> {
            let s = bytes.get(*pos..*pos + 8).ok_or_else(|| {
                StarError::IoError(String::from("EOF reading f64 in ZAMS"))
            })?;
            *pos += 8;
            Ok(f64::from_le_bytes(s.try_into().unwrap()))
        };
        let read_f64_vec =
            |pos: &mut usize, n: usize| -> Result<Vec<f64>, StarError> {
                let s = bytes.get(*pos..*pos + 8 * n).ok_or_else(|| {
                    StarError::IoError(String::from("EOF reading f64 slice"))
                })?;
                *pos += 8 * n;
                Ok(s.as_chunks::<8>()
                    .0
                    .iter()
                    .map(|&c| f64::from_le_bytes(c))
                    .collect())
            };

        let _version = read_u32(&mut pos)?;
        let n_models = read_u32(&mut pos)?;
        let initial_z = read_f64(&mut pos)?;
        let initial_y = read_f64(&mut pos)?;
        let species = 8_usize;
        let catalog = NuclideCatalog::builtin_ref();
        let iso_names =
            ["h1", "he3", "he4", "c12", "n14", "o16", "ne20", "mg24"];
        let chem_id: Vec<usize> = iso_names
            .iter()
            .map(|name| {
                catalog.get_nuclide_index(name).ok_or_else(|| {
                    StarError::IoError(format!("unknown ZAMS nuclide '{name}'"))
                })
            })
            .collect::<Result<Vec<usize>, StarError>>()?;

        let mut models = Vec::with_capacity(n_models);
        for _ in 0..n_models {
            let m_msun = read_f64(&mut pos)?;
            let nz = read_u32(&mut pos)?;
            let row_vals = read_f64_vec(&mut pos, nz * (5 + species))?;
            let mut lnd = Vec::with_capacity(nz);
            let mut ln_t = Vec::with_capacity(nz);
            let mut ln_r = Vec::with_capacity(nz);
            let mut lum = Vec::with_capacity(nz);
            let mut dq = Vec::with_capacity(nz);
            let mut xa = Vec::with_capacity(nz * species);
            for k in 0..nz {
                let b = k * (5 + species);
                lnd.push(row_vals[b]);
                ln_t.push(row_vals[b + 1]);
                ln_r.push(row_vals[b + 2]);
                lum.push(row_vals[b + 3]);
                dq.push(row_vals[b + 4]);
                // Preserve catalog `xa` values without renormalization,
                // matching upstream `read1_model` (`read_model.f90:648-650`).
                xa.extend_from_slice(&row_vals[b + 5..b + 5 + species]);
            }
            models.push(ZamsEntry {
                m_msun,
                index_m_msun: round_zams_index_mass(m_msun),
                nz,
                species,
                chem_id: chem_id.clone(),
                lnd,
                ln_t,
                ln_r,
                lum,
                dq,
                xa,
            });
        }
        Ok(Self {
            initial_z,
            initial_y,
            // The header of `data/star_data/zams_models/zams_z2m2_y28.data`
            // has `net_name 'basic.net'`.
            net_name: String::from("basic.net"),
            models,
        })
    }

    /// Parses an upstream ASCII `zams_*.data` file (`init_model.f90:155-394`).
    ///
    /// # Errors
    /// Returns [`StarError::IoError`] if parsing fails.
    pub fn parse_ascii(text: &str) -> Result<Self, StarError> {
        let mut lines = text.lines();
        let mut initial_z = 0.02;
        let mut initial_y = 0.28;
        let mut net_name: Option<String> = None;
        for line in lines.by_ref() {
            let trimmed = line.trim();
            if trimmed.starts_with("initial_Z")
                || trimmed.starts_with("initial_z")
            {
                if let Some(tok) = trimmed.split_whitespace().nth(1) {
                    initial_z = parse_fortran_f64(tok)?;
                }
            } else if trimmed.starts_with("initial_Y")
                || trimmed.starts_with("initial_y")
            {
                if let Some(tok) = trimmed.split_whitespace().nth(1) {
                    initial_y = parse_fortran_f64(tok)?;
                }
            } else if trimmed.starts_with("year_month_day_when_created") {
                // `read_zams_header` (`star/private/init_model.f90:291-303`):
                // an older file sets `ierr = -1` and `get1_zams_model` stops
                // (`:196-199`).
                if let Some(tok) = trimmed.split_whitespace().nth(1) {
                    let when = tok.parse::<i64>().map_err(|e| {
                        StarError::IoError(format!(
                            "invalid year_month_day_when_created: {e}"
                        ))
                    })?;
                    if when < MIN_WHEN_CREATED {
                        return Err(StarError::IoError(format!(
                            "sorry: you need to update the zams data file. \
                             found year_month_day_when_created = {when} but \
                             need at least {MIN_WHEN_CREATED} \
                             (star/private/init_model.f90:291-303)"
                        )));
                    }
                }
            } else if trimmed.starts_with("net_name") {
                net_name = trimmed
                    .split_whitespace()
                    .nth(1)
                    .map(|tok| tok.trim_matches(FORTRAN_QUOTES).to_string());
            } else if trimmed.starts_with("M/Msun") {
                break;
            }
        }
        let mut index_masses: Vec<f64> = Vec::new();
        for line in lines.by_ref() {
            let t = line.trim();
            if t == "1" {
                break;
            }
            if t.is_empty() {
                continue;
            }
            if let Some(tok) = t.split_whitespace().next() {
                if let Ok(m_idx) = parse_fortran_f64(tok) {
                    if m_idx <= 0.0 {
                        // Upstream `get1_zams_model` stops on `m2 <= 0`
                        // (`star/private/init_model.f90:212`).
                        break;
                    }
                    index_masses.push(m_idx);
                }
            }
        }

        let catalog = NuclideCatalog::builtin_ref();
        let mut models = Vec::new();
        while let Some(line) = lines.next() {
            let trimmed = line.trim();
            if trimmed.starts_with("M/Msun") {
                let m_tok =
                    trimmed.split_whitespace().nth(1).ok_or_else(|| {
                        StarError::IoError(String::from("missing M/Msun value"))
                    })?;
                let m_msun = parse_fortran_f64(m_tok)?;
                let mut nz = 0_usize;
                for hdr in lines.by_ref() {
                    let h = hdr.trim();
                    if h.starts_with("n_shells") {
                        let n_tok =
                            h.split_whitespace().nth(1).ok_or_else(|| {
                                StarError::IoError(String::from(
                                    "missing n_shells value",
                                ))
                            })?;
                        nz = n_tok.parse::<usize>().map_err(|e| {
                            StarError::IoError(format!("invalid n_shells: {e}"))
                        })?;
                    } else if h.starts_with("lnd ") || h.contains("lnT") {
                        let cols: Vec<&str> = h.split_whitespace().collect();
                        // Columns: [k?, lnd, lnT, lnR, L, dq, iso1, iso2, ...]
                        let lnd_pos = cols
                            .iter()
                            .position(|&c| c == "lnd")
                            .ok_or_else(|| {
                                StarError::IoError(format!(
                                    "missing 'lnd' column in ZAMS header: {h}"
                                ))
                            })?;
                        if lnd_pos + 5 > cols.len() {
                            return Err(StarError::IoError(format!(
                                "truncated ZAMS column header: {h}"
                            )));
                        }
                        let iso_cols = &cols[lnd_pos + 5..];
                        let species = iso_cols.len();
                        let chem_id: Vec<usize> = iso_cols
                            .iter()
                            .map(|name| {
                                catalog.get_nuclide_index(name).ok_or_else(
                                    || {
                                        StarError::IoError(format!(
                                            "unknown ZAMS nuclide '{name}'"
                                        ))
                                    },
                                )
                            })
                            .collect::<Result<Vec<usize>, StarError>>()?;
                        let mut lnd = Vec::with_capacity(nz);
                        let mut ln_t = Vec::with_capacity(nz);
                        let mut ln_r = Vec::with_capacity(nz);
                        let mut lum = Vec::with_capacity(nz);
                        let mut dq = Vec::with_capacity(nz);
                        let mut xa = Vec::with_capacity(nz * species);
                        for _ in 0..nz {
                            let row_line = lines.next().ok_or_else(|| {
                                StarError::IoError(String::from(
                                    "unexpected EOF in ZAMS zone table",
                                ))
                            })?;
                            let toks: Vec<&str> =
                                row_line.split_whitespace().collect();
                            if toks.len() < 6 + species {
                                return Err(StarError::IoError(format!(
                                    "short ZAMS zone line: {row_line}"
                                )));
                            }
                            lnd.push(parse_fortran_f64(toks[1])?);
                            ln_t.push(parse_fortran_f64(toks[2])?);
                            ln_r.push(parse_fortran_f64(toks[3])?);
                            lum.push(parse_fortran_f64(toks[4])?);
                            dq.push(parse_fortran_f64(toks[5])?);
                            // Preserve ASCII catalog `xa` values without
                            // renormalization (`read_model.f90:648-650`).
                            for j in 0..species {
                                xa.push(parse_fortran_f64(toks[6 + j])?);
                            }
                        }
                        let index_m_msun = index_masses
                            .get(models.len())
                            .copied()
                            .filter(|&m_idx| (m_idx - m_msun).abs() <= 1.0e-4)
                            .or_else(|| {
                                index_masses.iter().copied().find(|&m_idx| {
                                    (m_idx - m_msun).abs() <= 1.0e-4
                                })
                            })
                            .unwrap_or_else(|| round_zams_index_mass(m_msun));
                        models.push(ZamsEntry {
                            m_msun,
                            index_m_msun,
                            nz,
                            species,
                            chem_id,
                            lnd,
                            ln_t,
                            ln_r,
                            lum,
                            dq,
                            xa,
                        });
                        break;
                    }
                }
            }
        }
        let net_name = net_name.ok_or_else(|| {
            StarError::IoError(String::from(
                "ZAMS file header has no net_name (read_zams_header, star/private/init_model.f90:185)",
            ))
        })?;
        Ok(Self {
            initial_z,
            initial_y,
            net_name,
            models,
        })
    }
}

/// Parses a Fortran floating-point string (supporting `D`/`d` exponents and
/// 3-digit exponent overflows without `E`/`D`, e.g. `9.9999999999999982-100`).
pub(crate) fn parse_fortran_f64(s: &str) -> Result<f64, StarError> {
    let trimmed = s.trim();
    let cleaned = if trimmed.contains(['D', 'd']) {
        trimmed.replace(['D', 'd'], "e")
    } else {
        trimmed.to_string()
    };
    if let Ok(v) = cleaned.parse::<f64>() {
        return Ok(v);
    }
    // Handle Fortran 3-digit exponents that omit 'E'/'D' (e.g. `1.2345-100`)
    let bytes = cleaned.as_bytes();
    for i in (1..bytes.len()).rev() {
        if (bytes[i] == b'-' || bytes[i] == b'+')
            && bytes[i - 1] != b'e'
            && bytes[i - 1] != b'E'
        {
            let mut fixed = String::with_capacity(cleaned.len() + 1);
            fixed.push_str(&cleaned[..i]);
            fixed.push('e');
            fixed.push_str(&cleaned[i..]);
            if let Ok(v) = fixed.parse::<f64>() {
                return Ok(v);
            }
        }
    }
    Err(StarError::IoError(format!("invalid float '{s}'")))
}

/// Computes the initial ZAMS timestep in years (`yrs_for_init_timestep` in
/// `star/private/star_utils.f90:2900-2907`): `1d5` yr for `M <= 1 Msun`, else
/// `1d5 / M^2.5` (`#160`, `#169`).
#[must_use]
pub fn yrs_for_init_timestep(m_msun: f64) -> f64 {
    if m_msun <= 1.0 {
        1.0e5
    } else {
        1.0e5 / spyres_math::pow(m_msun, 2.5)
    }
}

/// Computes top-down outer-face enclosed mass fractions $q_k$ matching
/// `set_qs` in `star/private/star_utils.f90:729-752`.
fn face_q_from_dq(dq: &[f64]) -> Vec<f64> {
    let nz = dq.len();
    if nz == 0 {
        return Vec::new();
    }
    let mut q = vec![0.0; nz];
    q[0] = 1.0;
    let mut okay = true;
    for k in 1..nz {
        q[k] = q[k - 1] - dq[k - 1];
        if q[k] < 0.0 || q[k] > 1.0 {
            okay = false;
            break;
        }
    }
    if okay {
        return q;
    }
    let mut midq = 0_usize;
    let mut max_dq = dq[0];
    for (k, &val) in dq.iter().enumerate().skip(1) {
        if val > max_dq {
            max_dq = val;
            midq = k;
        }
    }
    let mut dqsum1 = 0.0;
    for k in 0..=midq {
        q[k] = 1.0 - dqsum1;
        dqsum1 += dq[k];
    }
    let mut dqsum2 = 0.0;
    for k in (midq + 1..nz).rev() {
        dqsum2 += dq[k];
        q[k] = dqsum2;
    }
    q
}

/// Interpolates profile `v1` from grid `dq1` onto grid `dq2` using upstream
/// piecewise-linear interpolation on top-down outer-face enclosed mass
/// fraction $q_k$ (`set_qs` and `interp_q` in
/// `star/private/star_utils.f90:729-752, 1232-1265`).
///
/// # Errors
/// Returns [`StarError`] if `dq1`/`v1` lengths are invalid or bracketing fails.
pub fn interp_q(
    dq1: &[f64],
    v1: &[f64],
    dq2: &[f64],
) -> Result<Vec<f64>, StarError> {
    let nz1 = dq1.len();
    let nz2 = dq2.len();
    if nz1 < 2 || v1.len() != nz1 {
        return Err(StarError::InvalidInput(String::from(
            "invalid dq1/v1 length in interp_q",
        )));
    }
    if nz2 == 0 {
        return Ok(Vec::new());
    }
    let q1 = face_q_from_dq(dq1);
    let q2 = face_q_from_dq(dq2);

    // `interp_q` with one structure variable and no species, at each `q2`
    // (`star/private/star_utils.f90:1232-1265`, as called from
    // `star/private/init_model.f90:447-455`).
    let mut out = Vec::with_capacity(nz2);
    let mut val = [0.0_f64];
    for &qval in &q2 {
        crate::state::star_utils_misc::interp_q(
            nz1,
            1,
            0,
            qval,
            v1,
            &[],
            &q1,
            dq1,
            &mut val,
            &mut [],
        )?;
        out.push(val[0]);
    }
    Ok(out)
}

/// Constructs an initial [`StarModel`] by logarithmic mass interpolation in a
/// [`ZamsCatalog`] (`get_zams_model` / `get1_zams_model` / `get1_mass` in
/// `star/private/init_model.f90:65-466`).
///
/// # Errors
/// Returns [`StarError`] if the catalog is empty, `controls.initial_mass` is
/// non-finite or non-positive, or interpolation / model initialization fails.
pub fn load_zams_model_from_catalog(
    catalog: &ZamsCatalog,
    controls: StarControls,
    job: StarJobControls,
) -> Result<StarModel, StarError> {
    load_zams_model_from_catalog_in_range(catalog, controls, job).map(|r| r.0)
}

/// Validates `catalog.initial_z` and `catalog.initial_y` against `controls`
/// (`read_zams_header`, `star/private/init_model.f90:304-330`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if either differs by more than `1e-3`
/// relative to the requested value.
pub(crate) fn check_zams_header_composition(
    catalog: &ZamsCatalog,
    controls: &StarControls,
) -> Result<(), StarError> {
    if (catalog.initial_z - controls.initial_z).abs()
        > 1.0e-3 * controls.initial_z
    {
        return Err(StarError::InvalidInput(format!(
            "WARNING: requested initial_z does not match zams file initial_z: \
             zams file initial_z {}, requested initial_z {} \
             (star/private/init_model.f90:304-316)",
            catalog.initial_z, controls.initial_z
        )));
    }
    if controls.initial_y > 0.0
        && (catalog.initial_y - controls.initial_y).abs()
            > 1.0e-3 * controls.initial_y
    {
        return Err(StarError::InvalidInput(format!(
            "WARNING: requested initial_y does not match zams file initial_y: \
             zams file initial_y {}, requested initial_y {} \
             (star/private/init_model.f90:317-330)",
            catalog.initial_y, controls.initial_y
        )));
    }
    Ok(())
}

/// [`load_zams_model_from_catalog`], also returning `in_range`
/// (`get1_zams_model`, `star/private/init_model.f90:138-333`): `false` when
/// `initial_mass` lay outside the catalog and the model was taken at the
/// edge mass, which `get_zams_model` then relaxes to the requested mass
/// (`:118-127`).
///
/// # Errors
/// As [`load_zams_model_from_catalog`], and if the catalog's `initial_z`
/// or (for `initial_y > 0`) `initial_y` differs from the controls by more
/// than `1d-3` of the requested value (`read_zams_header`,
/// `star/private/init_model.f90:304-330`; `get1_zams_model` stops on it,
/// `:196-199`).
pub(crate) fn load_zams_model_from_catalog_in_range(
    catalog: &ZamsCatalog,
    controls: StarControls,
    job: StarJobControls,
) -> Result<(StarModel, bool), StarError> {
    check_zams_header_composition(catalog, &controls)?;
    let m_target = controls.initial_mass;
    if catalog.models.is_empty() {
        return Err(StarError::InvalidInput(String::from(
            "empty ZAMS catalog",
        )));
    }
    // `if (is_bad(s% initial_mass)) call mesa_error` (`init_model.f90:
    // 87-90`); a non-positive mass falls through to the catalog edge and
    // `do_relax_mass` rejects it.
    if !m_target.is_finite() {
        return Err(StarError::InvalidInput(format!(
            "invalid initial_mass={m_target} for ZAMS catalog"
        )));
    }

    // Locate bracketing models matching upstream `get1_zams_model`
    // (`star/private/init_model.f90:209-243`):
    // - Scan in ascending mass for the first catalog entry with
    //   `m2 >= initial_mass` (`init_model.f90:221`).
    // - If the very first entry (`i == 0`, where `m1 == 0`) matches
    //   (including `initial_mass <= m_min`), clamp `m1 = m2`, `in_range = false`,
    //   and revise `initial_mass` to `m_min` (`init_model.f90:222-228`).
    // - If the end of the catalog is reached (`initial_mass > m_max`), clamp
    //   `m2 = m1`, `in_range = false`, and revise `initial_mass` to `m_max`
    //   (`init_model.f90:212-220`).
    // - Otherwise (`m_min < initial_mass <= m_max`), bracket `(i - 1, i)` so
    //   exact interior catalog masses (`initial_mass == m2`, e.g. `1.0` or
    //   `10.0`) interpolate onto `m1`'s grid with `alfa = 0` rather than
    //   copying `m2` directly (`init_model.f90:221, 240-241, 443-458`).
    let (idx1, idx2, in_range, m_effective) = match catalog
        .models
        .iter()
        .position(|entry| entry.index_m_msun >= m_target)
    {
        Some(0) => (0, 0, false, catalog.models[0].index_m_msun),
        Some(i2) => (i2 - 1, i2, true, m_target),
        None => {
            let last = catalog.models.len() - 1;
            (last, last, false, catalog.models[last].index_m_msun)
        }
    };
    let e1 = &catalog.models[idx1];
    let e2 = &catalog.models[idx2];

    let mut model_controls = controls;
    if !in_range {
        // Match `get1_zams_model` (`star/private/init_model.f90:217-218, 226-227`):
        // revise `initial_mass` to the clamped edge catalog mass.
        // `get_zams_model` then relaxes to the requested mass
        // (`init_model.f90:118-127`): see the `do_load_zams_model` route in
        // `init::job_init`.
        model_controls.initial_mass = m_effective;
    }

    let nz = e1.nz;
    let species = e1.species;
    // `get_chem_col_names` maps the first `species` (net size) isotope
    // columns of the file to the net's order, `perm(j) = net_iso(iso)`, and
    // `read1_model` stores column `j` in `xa(perm(j),k)`
    // (`star/private/read_model.f90:918-984`, `init_model.f90:410-427`).
    let net_chem: Vec<usize> = crate::micro::micro::get_or_load_net(
        &catalog.net_name,
        crate::micro::micro::active_net_search_dir().as_deref(),
    )?
    .chem_id
    .clone();
    let sp_net = net_chem.len();
    if species < sp_net {
        return Err(StarError::IoError(String::from(
            "get_chem_col_names: failed to find all of the names \
             (star/private/read_model.f90:940-944)",
        )));
    }
    let mut perm = Vec::with_capacity(sp_net);
    for &cid in &e1.chem_id[..sp_net] {
        // An isotope outside the net has `net_iso = 0` and is written to
        // `xa(0,k)`, out of bounds (#169).
        let p = net_chem.iter().position(|&c| c == cid).ok_or_else(|| {
            StarError::InvalidInput(String::from(
                "ZAMS file isotope column is not in the net: upstream writes \
                 xa(0,k) out of bounds (star/private/read_model.f90:976; #169)",
            ))
        })?;
        perm.push(p);
    }
    let mut seen = vec![false; sp_net];
    for &p in &perm {
        seen[p] = true;
    }
    if seen.iter().any(|&x| !x) {
        // A repeated column leaves a net species of `xa` unset (#169).
        return Err(StarError::InvalidInput(String::from(
            "ZAMS file isotope columns leave a net species unset \
             (star/private/read_model.f90:972-978; #169)",
        )));
    }
    let mut model = StarModel::new(nz, net_chem.clone(), job, model_controls);
    // `read_zams_header` sets `s% net_name` from the file header and
    // `set_net` loads that net before the models are read
    // (`star/private/init_model.f90:185-193`); a `&star_job` net change
    // applies later, in `do_star_job_controls_after`
    // (`star/job/run_star_support.f90:1912-1916`).
    model.with_internal_job_diff(
        "init_model:net_name:l185",
        "star/private/init_model.f90:185-193",
        |j| j.net_name.clone_from(&catalog.net_name),
    );
    model.dq.clone_from(&e1.dq);

    if idx1 == idx2 || e1.index_m_msun == e2.index_m_msun {
        model.lnd.clone_from(&e1.lnd);
        model.ln_t.clone_from(&e1.ln_t);
        model.ln_r.clone_from(&e1.ln_r);
        model.lum.clone_from(&e1.lum);
        for k in 0..nz {
            for (j, &p) in perm.iter().enumerate() {
                model.xa[k * sp_net + p] = e1.xa[k * species + j];
            }
        }
    } else {
        // Upstream MESA `get1_mass` (`star/private/init_model.f90:210, 254, 443-458`):
        // uses 8-decimal index-table masses m1, m2 for log-mass interpolation
        // onto `m1`'s `q` grid (`alfa = 0` when `initial_mass == m2`).
        let lnm1 = spyres_math::log(e1.index_m_msun);
        let lnm2 = spyres_math::log(e2.index_m_msun);
        let alfa = (spyres_math::log(m_effective) - lnm2) / (lnm1 - lnm2);
        let beta = 1.0 - alfa;

        let lnd2 = interp_q(&e2.dq, &e2.lnd, &e1.dq)?;
        let lnt2 = interp_q(&e2.dq, &e2.ln_t, &e1.dq)?;
        let lnr2 = interp_q(&e2.dq, &e2.ln_r, &e1.dq)?;
        let lum2 = interp_q(&e2.dq, &e2.lum, &e1.dq)?;

        for k in 0..nz {
            model.lnd[k] = alfa * e1.lnd[k] + beta * lnd2[k];
            model.ln_t[k] = alfa * e1.ln_t[k] + beta * lnt2[k];
            model.ln_r[k] = alfa * e1.ln_r[k] + beta * lnr2[k];
            model.lum[k] = alfa * e1.lum[k] + beta * lum2[k];
        }

        if e2.species != species {
            return Err(StarError::InvalidInput(format!(
                "ZAMS mass bracket species count mismatch: {} vs {}",
                species, e2.species
            )));
        }
        for (j, &cid) in e1.chem_id[..sp_net].iter().enumerate() {
            let j2 = e2.chem_id.iter().position(|&id| id == cid).ok_or_else(
                || {
                    StarError::InvalidInput(format!(
                        "ZAMS upper mass bracket missing chem_id {cid}"
                    ))
                },
            )?;
            let x2_col: Vec<f64> =
                (0..e2.nz).map(|k| e2.xa[k * species + j2]).collect();
            let x2_interp = interp_q(&e2.dq, &x2_col, &e1.dq)?;
            for k in 0..nz {
                let x1_kj = e1.xa[k * species + j];
                // Upstream `get1_mass` (`star/private/init_model.f90:455`)
                // blends `xa` linearly in log-mass without clamping or
                // renormalizing cell totals (`read_model.f90:649`).
                model.xa[k * sp_net + perm[j]] =
                    alfa * x1_kj + beta * x2_interp[k];
            }
        }
    }

    model.mstar = m_effective * M_SUN;
    (model.xmstar, model.mstar_start, model.mstar_old) =
        (model.mstar, model.mstar, model.mstar);
    // Upstream `alloc_star_data` initializes `model_number = 0` (`star/private/init.f90:367`).
    (model.model_number, model.star_age) = (0, 0.0);
    // `if (s% dt_next <= 0d0) s% dt_next = yrs_for_init_timestep(s)*secyer`
    // with `dt_next = 0` from `set_starting_star_data`
    // (`star/private/init.f90:722, 1015-1017`); the cap at
    // `max_years_for_timestep` follows `finish_load_model`
    // (`init.f90:1052-1053`).
    let dt_next = yrs_for_init_timestep(m_effective) * SECYER;
    // `model_builder` leaves `s% dt = 0` (`star/private/init.f90:896`), so
    // `finish_load_model`'s `set_vars(s, s% dt, ierr)` sees `dt = 0`
    // (`star/private/read_model.f90:162`).
    (model.dt, model.dt_next, model.dt_old) = (0.0, dt_next, 0.0);
    model.finish_init_model()?;
    Ok((model, in_range))
}

/// Relaxes a ZAMS model taken at the catalog's edge mass to `init_mass`,
/// as `get_zams_model` does when `get1_zams_model` reports `in_range =
/// .false.` (`star/private/init_model.f90:118-127`).
///
/// `dt_next` starts at `1d2*secyer`, `do_relax_mass` runs with
/// `lg_max_abs_mdot = -3.5` (`:78`), `initial_mass` is set back to
/// `init_mass`, and `dt_next` is limited to `1d2*secyer` again.
///
/// # Errors
/// The errors of `do_relax_mass`.
pub(crate) fn relax_out_of_range_zams_mass(
    model: &mut StarModel,
    init_mass: f64,
    extras: &mut dyn crate::inlist::runner::StarExtras,
) -> Result<(), StarError> {
    model.dt_next = 1.0e2 * SECYER;
    crate::init::relax_mass_comp::do_relax_mass(
        model, init_mass, -3.5, extras,
    )?;
    model.with_internal_controls_diff(
        "init_model:initial_mass",
        "star/private/init_model.f90",
        |c| c.initial_mass = init_mass,
    );
    // `init_model.o` `get_zams_model+0x3079`:
    // `minsd 0x10(%rax)[dt_next], %xmm0[1d2*secyer]`.
    model.dt_next = spyres_math::f_min_mesa(1.0e2 * SECYER, model.dt_next);
    Ok(())
}

/// Loads a ZAMS [`StarModel`] from the built-in `zams_z2m2_y28` catalog.
///
/// # Errors
/// Returns [`StarError`] if `controls.initial_mass` is non-finite, or if
/// model initialization fails.
pub fn load_zams_model(
    controls: StarControls,
    job: StarJobControls,
) -> Result<StarModel, StarError> {
    load_zams_model_with_case_dir(controls, job, None)
}

fn load_cached_zams_catalog(
    path: &Path,
) -> Result<Arc<ZamsCatalog>, StarError> {
    let key =
        std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let cache = MESA_DIR_ZAMS_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(cat) = cache.lock().ok().and_then(|g| g.get(&key).cloned()) {
        return Ok(cat);
    }
    let text = std::fs::read_to_string(path).map_err(|e| {
        StarError::IoError(format!(
            "failed to open ZAMS model file '{}': {e}",
            path.display()
        ))
    })?;
    let parsed = Arc::new(ZamsCatalog::parse_ascii(&text)?);
    if let Ok(mut g) = cache.lock() {
        g.insert(key, Arc::clone(&parsed));
    }
    Ok(parsed)
}

/// Loads a ZAMS [`StarModel`], resolving non-blank `&star_job::mesa_dir`
/// (`star/private/init_model.f90:162-173`): tries `case_dir/<zams_filename>`
/// first, then `<mesa_dir>/data/star_data/zams_models/<zams_filename>`, and
/// returns [`StarError::IoError`] if neither opens (`#1209`). Uses the
/// embedded `zams_z2m2_y28` catalog when `&star_job::mesa_dir` is blank.
///
/// # Errors
/// Returns [`StarError`] if `<zams_filename>` cannot be opened or parsed when
/// `mesa_dir` is set, if `controls.initial_mass` is invalid, or if
/// initialization fails.
pub fn load_zams_model_with_case_dir(
    controls: StarControls,
    job: StarJobControls,
    case_dir: Option<&Path>,
) -> Result<StarModel, StarError> {
    load_zams_model_with_case_dir_in_range(controls, job, case_dir).map(|r| r.0)
}

/// Resolved ZAMS catalog (`zams_z2m2_y28` built-in or file-cached custom table).
pub(crate) enum ResolvedZamsCatalog {
    Static(&'static ZamsCatalog),
    Cached(Arc<ZamsCatalog>),
}

impl Deref for ResolvedZamsCatalog {
    type Target = ZamsCatalog;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Static(cat) => cat,
            Self::Cached(cat) => cat,
        }
    }
}

/// Opens/resolves the ZAMS catalog for `controls.zams_filename` without
/// interpolating a model (`get1_zams_model` / `read_zams_header`,
/// `star/private/init_model.f90:162-191`).
///
/// # Errors
/// Returns [`StarError`] if `controls.zams_filename` cannot be found or parsed.
pub(crate) fn resolve_zams_catalog_for_case_dir(
    controls: &StarControls,
    job: &StarJobControls,
    case_dir: Option<&Path>,
) -> Result<ResolvedZamsCatalog, StarError> {
    if let Some(data_dir) = resolve_star_mesa_data_dir(&job.mesa_dir, case_dir)
    {
        let zams_name = controls.zams_filename.trim();
        let local_path = match case_dir {
            Some(dir) if !Path::new(zams_name).is_absolute() => {
                dir.join(zams_name)
            }
            _ => PathBuf::from(zams_name),
        };
        let mesa_zams_path = data_dir
            .join("star_data")
            .join("zams_models")
            .join(zams_name);
        if zams_name.is_empty() {
            return Err(StarError::IoError(format!(
                "failed to open ZAMS model file '' or '{}'",
                mesa_zams_path.display()
            )));
        }
        let chosen = if local_path.is_file() {
            &local_path
        } else if mesa_zams_path.is_file() {
            &mesa_zams_path
        } else {
            return Err(StarError::IoError(format!(
                "failed to open '{}' or '{}'",
                local_path.display(),
                mesa_zams_path.display()
            )));
        };
        let catalog = load_cached_zams_catalog(chosen)?;
        return Ok(ResolvedZamsCatalog::Cached(catalog));
    }
    // Without a MESA data directory the embedded copy stands in for
    // `<mesa_data_dir>/star_data/zams_models/zams_z2m2_y28.data`; any file
    // `get1_zams_model` opens first by its own name is still read
    // (`star/private/init_model.f90:162-173`).
    let zams_name = controls.zams_filename.trim();
    if !zams_name.is_empty() {
        let local_path = match case_dir {
            Some(dir) if !Path::new(zams_name).is_absolute() => {
                dir.join(zams_name)
            }
            _ => PathBuf::from(zams_name),
        };
        if local_path.is_file() {
            let catalog = load_cached_zams_catalog(&local_path)?;
            return Ok(ResolvedZamsCatalog::Cached(catalog));
        }
    }
    if zams_name != BUILTIN_ZAMS_FILENAME {
        return Err(StarError::IoError(format!(
            "failed to open '{zams_name}': no MESA data directory to search \
             (star/private/init_model.f90:162-173)"
        )));
    }
    Ok(ResolvedZamsCatalog::Static(ZamsCatalog::builtin()))
}

/// [`load_zams_model_with_case_dir`], also returning `in_range` (see
/// [`load_zams_model_from_catalog_in_range`]).
///
/// # Errors
/// As [`load_zams_model_with_case_dir`].
pub(crate) fn load_zams_model_with_case_dir_in_range(
    controls: StarControls,
    job: StarJobControls,
    case_dir: Option<&Path>,
) -> Result<(StarModel, bool), StarError> {
    let catalog = resolve_zams_catalog_for_case_dir(&controls, &job, case_dir)?;
    load_zams_model_from_catalog_in_range(&catalog, controls, job)
}

/// The data file the embedded catalog reproduces.
const BUILTIN_ZAMS_FILENAME: &str = "zams_z2m2_y28.data";
