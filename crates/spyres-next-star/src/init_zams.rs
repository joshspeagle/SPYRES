// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA `26.4.1` default ZAMS catalog loader (`#2205`, G13 PR 2a).
//!
//! Stateless two-pass reader over `zams_*.data` files (`star/private/
//! init_model.f90:65-466`): Pass 1 parses the header and mass index table,
//! resolves negative `initial_y`, validates composition and mass bracket, and
//! fails closed before reading any zone table when `in_range == false` or any
//! header invariant fails. Pass 2 streams forward and parses **only** the two
//! bracketing entries.
//!
//! Zero process-wide global caches (`OnceLock` / `static`), zero frozen crates
//! in `[dependencies]`, and exact preservation of MESA's ZAMS quirks:
//! - `initial_y < 0.0` resolves to `clamp(0.24 + 2.0 * initial_z, 0.0, 1.0)`.
//! - Ascending 8-decimal `index_m_msun >= m_target` bracket: `m_target == m_min`
//!   and `m_target < m_min` return `in_range = false` (refused naming
//!   `do_relax_mass`); exact interior masses (e.g. `1.0`) bracket
//!   `(idx - 1, idx)` and interpolate onto `idx - 1`'s `q` grid with
//!   `alfa = 0.0, beta = 1.0`.
//! - No renormalization and no `do_clean1` on ZAMS load (raw catalog totals
//!   preserved verbatim, `read_model.f90:648-650`).
//! - `MLT_VC` omitted from `State::fields` (fresh MLT / TDC Cox fallback on
//!   step 1).

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use spyres_next_engine::state::{InnerBoundary, SpeciesMajor, State};
use spyres_next_num::{Exact, MathPolicy};

use crate::consts::{M_SUN, YEAR};
use crate::error::ToyError as StarError;
use crate::init_mod::{
    apply_overrides, apply_remove_initial_center,
    apply_uniform_initial_composition, parse_fortran_f64, parse_zone_f64,
    remap_species_major_for_net, yrs_for_init_timestep, LoadedModel, ModHeader,
    StartOverrides,
};
use crate::species::Species;

/// Oldest accepted ZAMS catalog date (`min_when_created`,
/// `star/private/init_model.f90:30`).
const MIN_WHEN_CREATED: i64 = 20_081_212;

/// Relative tolerance on header `initial_z` and `initial_y` checks
/// (`star/private/init_model.f90:304-330`).
const Z_Y_REL_TOL: f64 = 1.0e-3;

const FORTRAN_QUOTES: [char; 2] = ['\'', '"'];

/// Resolves MESA's default negative `initial_y` (`star/private/init.f90:
/// 891-894`, `star/defaults/controls.defaults:63,73`):
/// when `initial_y < 0.0`, returns `clamp(0.24 + 2.0 * initial_z, 0.0, 1.0)`.
#[must_use]
pub fn resolve_initial_y(initial_z: f64, initial_y: f64) -> f64 {
    if initial_y < 0.0 {
        (0.24 + 2.0 * initial_z).clamp(0.0, 1.0)
    } else {
        initial_y
    }
}

/// Request specification for loading a default ZAMS starting model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZamsSpec {
    /// Requested stellar mass (`Msun`).
    pub initial_mass: f64,
    /// Requested initial metallicity `initial_z`.
    pub initial_z: f64,
    /// Requested initial helium mass fraction `initial_y` (`< 0.0` resolves
    /// via [`resolve_initial_y`]).
    pub initial_y: f64,
    /// Optional `&star_job` scalar / `net_change` overrides applied post-build.
    pub overrides: StartOverrides,
}

/// Header and mass index table from a MESA `zams_*.data` catalog.
#[derive(Debug, Clone, PartialEq)]
pub struct ZamsHeader {
    /// Catalog initial metallicity (`initial_z`).
    pub initial_z: f64,
    /// Catalog initial helium mass fraction (`initial_y`).
    pub initial_y: f64,
    /// Network name recorded in header (`net_name`).
    pub net_name: String,
    /// Number of species recorded in header (`species`).
    pub species: usize,
    /// Creation date (`year_month_day_when_created`).
    pub year_month_day_when_created: i64,
    /// Ordered `(index_m_msun, n_shells)` table entries from the catalog index.
    pub index_masses: Vec<(f64, usize)>,
}

/// Single pre-computed ZAMS model entry from a `zams_*.data` catalog.
#[derive(Debug, Clone, PartialEq)]
pub struct ZamsEntry {
    /// Header stellar mass (`Msun`).
    pub m_msun: f64,
    /// 8-decimal catalog index mass (`Msun`).
    pub index_m_msun: f64,
    /// Number of zones (`n_shells`).
    pub nz: usize,
    /// Isotope column names in file order.
    pub iso_names: Vec<String>,
    /// Cell-centered `ln(rho / g cm^-3)` (`len = nz`).
    pub lnd: Vec<f64>,
    /// Cell-centered `ln(T / K)` (`len = nz`).
    pub ln_t: Vec<f64>,
    /// Outer-face `ln(R / cm)` (`len = nz`).
    pub ln_r: Vec<f64>,
    /// Outer-face luminosity `L` (`erg s^-1`, `len = nz`).
    pub lum: Vec<f64>,
    /// Cell relative mass fraction `dq` (`len = nz`).
    pub dq: Vec<f64>,
    /// Row-major cell mass fractions `xa[k * species + j]`.
    pub xa: Vec<f64>,
}

/// Optional caller-held ZAMS catalog for explicit reuse across multiple
/// stars (no process-wide global cache).
#[derive(Debug, Clone, PartialEq)]
pub struct ZamsCatalog {
    /// Catalog header and mass index table.
    pub header: ZamsHeader,
    /// Parsed ZAMS model entries in ascending mass order.
    pub models: Vec<ZamsEntry>,
}

impl ZamsCatalog {
    /// Parses a complete ASCII `zams_*.data` catalog string.
    ///
    /// # Errors
    /// Returns [`StarError::Model`] on malformed headers, outdated catalog
    /// dates, missing `net_name`, or non-finite/short zone rows.
    pub fn parse_ascii(text: &str) -> Result<Self, StarError> {
        let mut cursor = std::io::Cursor::new(text.as_bytes());
        let mut buf = String::new();
        let header = parse_catalog_header(&mut cursor, &mut buf)?;
        let mut models = Vec::with_capacity(header.index_masses.len());
        let mut idx = 0_usize;
        while next_line(&mut cursor, &mut buf)? {
            let t = buf.trim();
            if t.starts_with("M/Msun") && !t.contains("n_shells") {
                let m_line = t.to_owned();
                let entry = parse_model_entry(
                    &m_line,
                    &mut cursor,
                    &mut buf,
                    &header,
                    idx,
                )?;
                models.push(entry);
                idx += 1;
            }
        }
        Ok(Self { header, models })
    }
}

/// Top-down outer-face enclosed mass fractions `q_k` matching `set_qs`
/// (`star/private/star_utils.f90:729-752`), with two-sided `midq` fallback.
#[must_use]
pub fn face_q_from_dq(dq: &[f64]) -> Vec<f64> {
    let nz = dq.len();
    if nz == 0 {
        return Vec::new();
    }
    let mut q = vec![0.0_f64; nz];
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
    let mut dqsum1 = 0.0_f64;
    for k in 0..=midq {
        q[k] = 1.0 - dqsum1;
        dqsum1 += dq[k];
    }
    let mut dqsum2 = 0.0_f64;
    for k in (midq + 1..nz).rev() {
        dqsum2 += dq[k];
        q[k] = dqsum2;
    }
    q
}

/// Piecewise-linear interpolation of profile `v1` on grid `dq1` onto grid
/// `dq2` (`star/private/star_utils.f90:1232-1265`).
///
/// # Errors
/// Returns [`StarError::Model`] if `dq1`/`v1` lengths are invalid or any `q2`
/// value cannot be bracketed in `q1`.
pub fn interp_q(
    dq1: &[f64],
    v1: &[f64],
    dq2: &[f64],
) -> Result<Vec<f64>, StarError> {
    let nz1 = dq1.len();
    if nz1 < 2 || v1.len() != nz1 {
        return Err(StarError::Model(
            "init_zams: invalid dq1/v1 length in interp_q".to_owned(),
        ));
    }
    if dq2.is_empty() {
        return Ok(Vec::new());
    }
    let q1 = face_q_from_dq(dq1);
    let q2 = face_q_from_dq(dq2);
    let mut out = Vec::with_capacity(dq2.len());
    for &qval in &q2 {
        if qval <= q1[nz1 - 1] {
            out.push(v1[nz1 - 1]);
            continue;
        }
        if qval > q1[0] {
            return Err(StarError::Model(format!(
                "init_zams: interp_q cannot bracket qval={qval} above q1[0]={}",
                q1[0]
            )));
        }
        let mut lo = 0_usize;
        let mut hi = nz1 - 1;
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if q1[mid] >= qval {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let alfa = (qval - q1[lo + 1]) / dq1[lo];
        out.push(alfa * v1[lo] + (1.0 - alfa) * v1[lo + 1]);
    }
    Ok(out)
}

/// Validates header date and requested `(initial_z, initial_y)` after
/// resolving negative `initial_y`.
fn validate_zams_header(
    hdr: &ZamsHeader,
    spec: &ZamsSpec,
) -> Result<(), StarError> {
    if hdr.year_month_day_when_created < MIN_WHEN_CREATED {
        return Err(StarError::Model(format!(
            "init_zams: outdated ZAMS catalog \
             year_month_day_when_created={} (need >= {MIN_WHEN_CREATED})",
            hdr.year_month_day_when_created
        )));
    }
    if !spec.initial_z.is_finite() || spec.initial_z <= 0.0 {
        return Err(StarError::Model(format!(
            "init_zams: invalid initial_z={}",
            spec.initial_z
        )));
    }
    if (hdr.initial_z - spec.initial_z).abs() > Z_Y_REL_TOL * spec.initial_z {
        return Err(StarError::Model(format!(
            "init_zams: initial_z mismatch: catalog={}, requested={}",
            hdr.initial_z, spec.initial_z
        )));
    }
    let y_req = resolve_initial_y(spec.initial_z, spec.initial_y);
    if !y_req.is_finite() {
        return Err(StarError::Model(format!(
            "init_zams: invalid initial_y={}",
            spec.initial_y
        )));
    }
    if y_req > 0.0 && (hdr.initial_y - y_req).abs() > Z_Y_REL_TOL * y_req {
        return Err(StarError::Model(format!(
            "init_zams: initial_y mismatch: catalog={}, requested={y_req}",
            hdr.initial_y
        )));
    }
    Ok(())
}

/// Selects bracketing indices matching `get1_zams_model`
/// (`star/private/init_model.f90:209-243`). Refuses `in_range == false`
/// (`m_target <= m_min` or `m_target > m_max`) explicitly naming
/// `do_relax_mass`.
fn bracket_zams_index(
    index_masses: &[(f64, usize)],
    m_target: f64,
) -> Result<(usize, usize), StarError> {
    if !m_target.is_finite() {
        return Err(StarError::Model(format!(
            "init_zams: invalid non-finite initial_mass={m_target}"
        )));
    }
    if index_masses.is_empty() {
        return Err(StarError::Model(
            "init_zams: empty ZAMS mass index table".to_owned(),
        ));
    }
    match index_masses.iter().position(|&(m, _)| m >= m_target) {
        Some(0) => Err(StarError::Model(format!(
            "init_zams: initial_mass={m_target} <= catalog min {} \
             (in_range=false); requires do_relax_mass",
            index_masses[0].0
        ))),
        Some(i2) => Ok((i2 - 1, i2)),
        None => Err(StarError::Model(format!(
            "init_zams: initial_mass={m_target} > catalog max {} \
             (in_range=false); requires do_relax_mass",
            index_masses[index_masses.len() - 1].0
        ))),
    }
}

fn next_line(
    reader: &mut impl BufRead,
    buf: &mut String,
) -> Result<bool, StarError> {
    buf.clear();
    let n = reader.read_line(buf).map_err(StarError::Io)?;
    Ok(n > 0)
}

fn parse_catalog_header(
    reader: &mut impl BufRead,
    buf: &mut String,
) -> Result<ZamsHeader, StarError> {
    let mut initial_z = None;
    let mut initial_y = None;
    let mut net_name = None;
    let mut species = 0_usize;
    let mut when = None;
    let mut saw_index = false;

    while next_line(reader, buf)? {
        let t = buf.trim();
        if t.is_empty() || t.starts_with('!') {
            continue;
        }
        if t.starts_with("M/Msun") {
            saw_index = true;
            break;
        }
        if let Some(tok) = t
            .strip_prefix("initial_Z")
            .or_else(|| t.strip_prefix("initial_z"))
            .and_then(|r| r.split_whitespace().next())
        {
            initial_z = Some(parse_fortran_f64(tok)?);
        } else if let Some(tok) = t
            .strip_prefix("initial_Y")
            .or_else(|| t.strip_prefix("initial_y"))
            .and_then(|r| r.split_whitespace().next())
        {
            initial_y = Some(parse_fortran_f64(tok)?);
        } else if let Some(tok) = t
            .strip_prefix("year_month_day_when_created")
            .and_then(|r| r.split_whitespace().next())
        {
            let ymd = tok.parse::<i64>().map_err(|e| {
                StarError::Model(format!(
                    "init_zams: invalid year_month_day_when_created '{tok}': {e}"
                ))
            })?;
            when = Some(ymd);
        } else if let Some(tok) = t
            .strip_prefix("net_name")
            .and_then(|r| r.split_whitespace().next())
        {
            net_name = Some(tok.trim_matches(FORTRAN_QUOTES).to_owned());
        } else if let Some(tok) = t
            .strip_prefix("species")
            .and_then(|r| r.split_whitespace().next())
        {
            species = tok.parse::<usize>().map_err(|e| {
                StarError::Model(format!(
                    "init_zams: invalid species '{tok}': {e}"
                ))
            })?;
        }
    }

    let year_month_day_when_created = when.ok_or_else(|| {
        StarError::Model(format!(
            "init_zams: ZAMS file header has no year_month_day_when_created \
             (MESA starts from -1 and requires >= {MIN_WHEN_CREATED})"
        ))
    })?;
    let initial_z = initial_z.ok_or_else(|| {
        StarError::Model(
            "init_zams: ZAMS file header has no initial_Z".to_owned(),
        )
    })?;
    let initial_y = initial_y.ok_or_else(|| {
        StarError::Model(
            "init_zams: ZAMS file header has no initial_Y".to_owned(),
        )
    })?;
    let net_name = net_name.ok_or_else(|| {
        StarError::Model(
            "init_zams: ZAMS file header has no net_name".to_owned(),
        )
    })?;
    if !saw_index {
        return Err(StarError::Model(
            "init_zams: missing mass index table ('M/Msun n_shells')"
                .to_owned(),
        ));
    }
    let index_masses = parse_index_table(reader, buf)?;

    Ok(ZamsHeader {
        initial_z,
        initial_y,
        net_name,
        species,
        year_month_day_when_created,
        index_masses,
    })
}

fn parse_index_table(
    reader: &mut impl BufRead,
    buf: &mut String,
) -> Result<Vec<(f64, usize)>, StarError> {
    let mut index_masses = Vec::new();
    while next_line(reader, buf)? {
        let t = buf.trim();
        if t == "1" {
            break;
        }
        if t.is_empty() {
            continue;
        }
        let mut toks = t.split_whitespace();
        let Some(m_tok) = toks.next() else { continue };
        let Ok(m_idx) = parse_fortran_f64(m_tok) else {
            continue;
        };
        if m_idx <= 0.0 {
            break;
        }
        let nz = toks
            .next()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        index_masses.push((m_idx, nz));
    }
    Ok(index_masses)
}

fn parse_model_entry(
    m_line: &str,
    reader: &mut impl BufRead,
    buf: &mut String,
    hdr: &ZamsHeader,
    model_idx: usize,
) -> Result<ZamsEntry, StarError> {
    let m_tok = m_line.split_whitespace().nth(1).ok_or_else(|| {
        StarError::Model("init_zams: missing M/Msun value".to_owned())
    })?;
    let m_msun = parse_fortran_f64(m_tok)?;
    let &(index_m_msun, index_nz) =
        hdr.index_masses.get(model_idx).ok_or_else(|| {
            StarError::Model(format!(
                "init_zams: model {model_idx} (M={m_msun}) has no catalog index entry"
            ))
        })?;
    if (index_m_msun - m_msun).abs() > 1.0e-4 {
        return Err(StarError::Model(format!(
            "init_zams: model {model_idx} mass M={m_msun} differs from index \
             mass {index_m_msun} by {:.3e} (> 1e-4)",
            (index_m_msun - m_msun).abs()
        )));
    }
    let mut nz = 0_usize;
    let mut col_names: Vec<String> = Vec::new();
    while next_line(reader, buf)? {
        let h = buf.trim();
        if let Some(tok) = h
            .strip_prefix("n_shells")
            .and_then(|r| r.split_whitespace().next())
        {
            nz = tok.parse::<usize>().map_err(|e| {
                StarError::Model(format!(
                    "init_zams: invalid n_shells '{tok}': {e}"
                ))
            })?;
        } else if h.starts_with("lnd ") || h.contains("lnT") {
            col_names = h.split_whitespace().map(str::to_owned).collect();
            break;
        }
    }
    if nz != index_nz {
        return Err(StarError::Model(format!(
            "init_zams: model {model_idx} (M={m_msun}) n_shells={nz} differs \
             from index n_shells={index_nz}"
        )));
    }
    let lnd_pos =
        col_names.iter().position(|c| c == "lnd").ok_or_else(|| {
            StarError::Model(
                "init_zams: missing 'lnd' column header".to_owned(),
            )
        })?;
    if lnd_pos + 5 > col_names.len() || nz == 0 {
        return Err(StarError::Model(format!(
            "init_zams: invalid ZAMS model header at index {model_idx} (nz={nz})"
        )));
    }
    let iso_names = col_names[lnd_pos + 5..].to_vec();
    let ns = iso_names.len();
    let mut lnd = Vec::with_capacity(nz);
    let mut ln_t = Vec::with_capacity(nz);
    let mut ln_r = Vec::with_capacity(nz);
    let mut lum = Vec::with_capacity(nz);
    let mut dq = Vec::with_capacity(nz);
    let mut xa = Vec::with_capacity(nz * ns);
    for k in 0..nz {
        let zone = k + 1;
        if !next_line(reader, buf)? {
            return Err(StarError::Model(format!(
                "init_zams: unexpected EOF at zone {zone}/{nz} (model {model_idx})"
            )));
        }
        let toks: Vec<&str> = buf.split_whitespace().collect();
        if toks.len() < lnd_pos + 6 + ns {
            return Err(StarError::Model(format!(
                "init_zams: short row at zone {zone} (model {model_idx}): got {}",
                toks.len()
            )));
        }
        let base = 1 + lnd_pos;
        lnd.push(parse_zone_f64(toks[base], zone, "lnd")?);
        ln_t.push(parse_zone_f64(toks[base + 1], zone, "lnT")?);
        ln_r.push(parse_zone_f64(toks[base + 2], zone, "lnR")?);
        lum.push(parse_zone_f64(toks[base + 3], zone, "L")?);
        dq.push(parse_zone_f64(toks[base + 4], zone, "dq")?);
        for (j, name) in iso_names.iter().enumerate() {
            xa.push(parse_zone_f64(toks[base + 5 + j], zone, name)?);
        }
    }
    Ok(ZamsEntry {
        m_msun,
        index_m_msun,
        nz,
        iso_names,
        lnd,
        ln_t,
        ln_r,
        lum,
        dq,
        xa,
    })
}

struct InterpProfiles {
    ln_rho: Vec<f64>,
    ln_t: Vec<f64>,
    ln_r: Vec<f64>,
    lum: Vec<f64>,
    x: SpeciesMajor,
}

fn interpolate_entries(
    e1: &ZamsEntry,
    e2: &ZamsEntry,
    m_target: f64,
) -> Result<InterpProfiles, StarError> {
    let nz = e1.nz;
    let ns = e1.iso_names.len();
    if e2.iso_names.len() != ns {
        return Err(StarError::Model(format!(
            "init_zams: bracket species count mismatch: {ns} vs {}",
            e2.iso_names.len()
        )));
    }
    let mut x = SpeciesMajor::zeros(ns, nz);
    if e1.index_m_msun.to_bits() == e2.index_m_msun.to_bits() {
        for k in 0..nz {
            for s in 0..ns {
                x.set(s, k, e1.xa[k * ns + s]);
            }
        }
        return Ok(InterpProfiles {
            ln_rho: e1.lnd.clone(),
            ln_t: e1.ln_t.clone(),
            ln_r: e1.ln_r.clone(),
            lum: e1.lum.clone(),
            x,
        });
    }
    let log_m1 = Exact::ln(e1.index_m_msun);
    let log_m2 = Exact::ln(e2.index_m_msun);
    let alfa = (Exact::ln(m_target) - log_m2) / (log_m1 - log_m2);
    let beta = 1.0 - alfa;

    let rho_hi = interp_q(&e2.dq, &e2.lnd, &e1.dq)?;
    let temp_hi = interp_q(&e2.dq, &e2.ln_t, &e1.dq)?;
    let rad_hi = interp_q(&e2.dq, &e2.ln_r, &e1.dq)?;
    let lum_hi = interp_q(&e2.dq, &e2.lum, &e1.dq)?;
    let ln_rho = (0..nz)
        .map(|k| alfa * e1.lnd[k] + beta * rho_hi[k])
        .collect();
    let ln_t = (0..nz)
        .map(|k| alfa * e1.ln_t[k] + beta * temp_hi[k])
        .collect();
    let ln_r = (0..nz)
        .map(|k| alfa * e1.ln_r[k] + beta * rad_hi[k])
        .collect();
    let lum = (0..nz)
        .map(|k| alfa * e1.lum[k] + beta * lum_hi[k])
        .collect();

    let mut x2_col = vec![0.0_f64; e2.nz];
    for (j, name) in e1.iso_names.iter().enumerate() {
        let j2 =
            e2.iso_names.iter().position(|n| n == name).ok_or_else(|| {
                StarError::Model(format!(
                    "init_zams: upper bracket missing species '{name}'"
                ))
            })?;
        for (k, dst) in x2_col.iter_mut().enumerate() {
            *dst = e2.xa[k * ns + j2];
        }
        let x2_interp = interp_q(&e2.dq, &x2_col, &e1.dq)?;
        for k in 0..nz {
            // Raw catalog blend without clamping or renormalization
            // (`read_model.f90:648-650`, `init_model.f90:455`).
            x.set(j, k, alfa * e1.xa[k * ns + j] + beta * x2_interp[k]);
        }
    }
    Ok(InterpProfiles {
        ln_rho,
        ln_t,
        ln_r,
        lum,
        x,
    })
}

fn build_zams_model(
    hdr: &ZamsHeader,
    e1: &ZamsEntry,
    e2: &ZamsEntry,
    target: &Species,
    spec: &ZamsSpec,
) -> Result<LoadedModel, StarError> {
    let m_target = spec.initial_mass;
    let InterpProfiles {
        ln_rho,
        ln_t,
        ln_r,
        lum,
        x: raw_x,
    } = interpolate_entries(e1, e2, m_target)?;
    let same_set = e1.iso_names.len() == target.n()
        && e1.iso_names.iter().all(|n| target.index(n).is_some());
    let x = if same_set {
        let nz = e1.nz;
        let mut mapped = SpeciesMajor::zeros(target.n(), nz);
        for (offset, name) in e1.iso_names.iter().enumerate() {
            let ti = target.index(name).ok_or_else(|| {
                StarError::Model(format!("init_zams: missing species '{name}'"))
            })?;
            for k in 0..nz {
                mapped.set(ti, k, raw_x.get(offset, k));
            }
        }
        mapped
    } else if spec.overrides.net_change {
        remap_species_major_for_net(
            &raw_x,
            &e1.iso_names,
            &hdr.net_name,
            target,
            &ln_t,
            &[],
            hdr.initial_z,
            &spec.overrides,
        )?
    } else {
        return Err(StarError::Model(format!(
            "init_zams: catalog net '{}' species {:?} do not match target \
             {:?} (set net_change for change_net/change_initial_net)",
            hdr.net_name,
            e1.iso_names,
            target.names()
        )));
    };

    let mstar = m_target * M_SUN;
    let dm: Vec<f64> = e1.dq.iter().map(|&d| d * mstar).collect();
    let header = ModHeader {
        file_type: Some(1),
        m_msun: m_target,
        model_number: 0,
        star_age_yr: 0.0,
        initial_z: hdr.initial_z,
        n_shells: e1.nz,
        net_name: hdr.net_name.clone(),
        species_count: e1.iso_names.len(),
        ..ModHeader::default()
    };
    let state = State {
        dm,
        ln_rho,
        ln_t,
        ln_r,
        lum,
        vel: None,
        u: None,
        j_rot: None,
        x,
        age: 0.0,
        dt: 0.0,
        model_number: 0,
        inner: InnerBoundary {
            m: 0.0,
            r: 0.0,
            l: 0.0,
        },
        fields: Vec::new(),
    };
    let mut loaded = LoadedModel {
        state,
        header,
        has_mlt_vc: false,
        cumulative_energy_error: 0.0,
        num_retries: 0,
        dt_next: Some(yrs_for_init_timestep(m_target) * YEAR),
        prev_dt: None,
        prev_mass_g: None,
        prev_n_shells: None,
    };
    apply_overrides(&mut loaded, &spec.overrides);
    apply_uniform_initial_composition(
        &mut loaded.state,
        target,
        &spec.overrides,
    )?;
    apply_remove_initial_center(&mut loaded, &spec.overrides)?;
    Ok(loaded)
}

/// Builds a default ZAMS [`LoadedModel`] from an already-parsed caller-held
/// [`ZamsCatalog`] (zero global state).
///
/// # Errors
/// Returns [`StarError::Model`] on invalid header/composition, out-of-range
/// mass (`in_range == false`, naming `do_relax_mass`), or species mismatch.
pub fn load_zams_from_catalog(
    catalog: &ZamsCatalog,
    target: &Species,
    spec: &ZamsSpec,
) -> Result<LoadedModel, StarError> {
    validate_zams_header(&catalog.header, spec)?;
    let (idx1, idx2) =
        bracket_zams_index(&catalog.header.index_masses, spec.initial_mass)?;
    let (Some(e1), Some(e2)) =
        (catalog.models.get(idx1), catalog.models.get(idx2))
    else {
        return Err(StarError::Model(format!(
            "init_zams: catalog missing bracket entries ({idx1}, {idx2})"
        )));
    };
    build_zams_model(&catalog.header, e1, e2, target, spec)
}

/// Streams a `zams_*.data` catalog from disk in two logical passes on one
/// buffered reader: validates header, `initial_z`/`initial_y`, and mass
/// bracket first, then parses **only** the two bracketing models, returning
/// both the interpolated [`LoadedModel`] and the catalog [`ZamsHeader`].
///
/// # Errors
/// Returns [`StarError::Io`] if the file cannot be read, or [`StarError::Model`]
/// on invalid headers, outdated dates, composition mismatch, out-of-range mass
/// (`do_relax_mass`), non-finite zone values, or species mismatch.
pub fn load_zams_file_with_header(
    path: &Path,
    target: &Species,
    spec: &ZamsSpec,
) -> Result<(LoadedModel, ZamsHeader), StarError> {
    let file = File::open(path).map_err(StarError::Io)?;
    let mut reader = BufReader::new(file);
    let mut buf = String::new();
    let hdr = parse_catalog_header(&mut reader, &mut buf)?;
    validate_zams_header(&hdr, spec)?;
    let (idx1, idx2) =
        bracket_zams_index(&hdr.index_masses, spec.initial_mass)?;

    let mut e1: Option<ZamsEntry> = None;
    let mut e2: Option<ZamsEntry> = None;
    let mut model_idx = 0_usize;
    while next_line(&mut reader, &mut buf)? {
        let t = buf.trim();
        if t.starts_with("M/Msun") && !t.contains("n_shells") {
            if model_idx == idx1 {
                let m_line = t.to_owned();
                e1 = Some(parse_model_entry(
                    &m_line,
                    &mut reader,
                    &mut buf,
                    &hdr,
                    model_idx,
                )?);
            } else if model_idx == idx2 {
                let m_line = t.to_owned();
                e2 = Some(parse_model_entry(
                    &m_line,
                    &mut reader,
                    &mut buf,
                    &hdr,
                    model_idx,
                )?);
            }
            if model_idx >= idx2 {
                break;
            }
            model_idx += 1;
        }
    }
    let (Some(e1), Some(e2)) = (e1, e2) else {
        return Err(StarError::Model(format!(
            "init_zams: catalog EOF before bracket entries ({idx1}, {idx2})"
        )));
    };
    let model = build_zams_model(&hdr, &e1, &e2, target, spec)?;
    Ok((model, hdr))
}

/// As [`load_zams_file_with_header`], discarding the catalog header.
///
/// # Errors
/// Propagates errors from [`load_zams_file_with_header`].
pub fn load_zams_file(
    path: &Path,
    target: &Species,
    spec: &ZamsSpec,
) -> Result<LoadedModel, StarError> {
    Ok(load_zams_file_with_header(path, target, spec)?.0)
}
