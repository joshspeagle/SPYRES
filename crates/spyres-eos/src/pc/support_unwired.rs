// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim ports of the remaining `eos/private/pc_support.f90`
//! routines (`get_FITION9`, `get_FITION9::build_FITION9_data`,
//! `get_FSCRliq8`, `load_eosPC_support_Info::failed`, `Read_Cache`, and
//! `FITION9`).

use std::io::{BufReader, BufWriter, Read, Write as _};
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use spyres_chem::MAX_EL_Z;
use spyres_const::{LN10, ONE_SIXTH};
use spyres_interp1d::interp_pm;
use spyres_interp2d::{interp_mkbicub_db, BicubicBc};
use spyres_math::{
    atan, exp, exp10, log, numerics_mode, pow2, pow3, str_to_double,
    NumericsMode,
};
use spyres_utils::is_bad;

use crate::fortran_cvttsd2si;
use crate::pc::excor_table::{
    EXCOR7_DLOG_GAME, EXCOR7_DLOG_RS, EXCOR7_LOG_GAME_MAX, EXCOR7_LOG_GAME_MIN,
    EXCOR7_LOG_RS_MAX, EXCOR7_LOG_RS_MIN, EXCOR7_N_LN_GAME, EXCOR7_N_LN_RS,
};
use crate::pc::fscrliq8_table::fscrliq8_table_point;
use crate::types::EosError;

/// Number of quantities stored in `FITION9` and `FSCRliq8` tables
/// (`eos/private/pc_support.f90:48`, `eos/public/eos_def.f90:382`).
pub const NVALS_FITION9: usize = 6;
/// Number of quantities stored in `FSCRliq8` tables (`eos/private/pc_support.f90:48`).
pub const NVALS_FSCRLIQ8: usize = 6;

const FITION9_LOG_GAMI_MIN: f64 = -2.0;
const FITION9_LOG_GAMI_MAX: f64 = 6.5;
const FITION9_DLOG_GAMI: f64 = 1.0e-2;

/// Output from [`fition9`] (`eos/private/pc_support.f90:997-1040`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fition9Output {
    /// Ion-ion Coulomb liquid Helmholtz free energy `FION / (N_i k_B T)`.
    pub fion: f64,
    /// Ion-ion Coulomb internal energy `UION / (N_i k_B T)`.
    pub uion: f64,
    /// Ion-ion Coulomb pressure `PION / (n_i k_B T)`.
    pub pion: f64,
    /// Ion-ion Coulomb heat capacity `CVii / (N_i k_B)`.
    pub cvii: f64,
    /// `PDTii = PION + d(PION)/d ln T`.
    pub pdtii: f64,
    /// `PDRii = PION + d(PION)/d ln rho`.
    pub pdrii: f64,
}

/// Output from [`get_fition9`] (`eos/private/pc_support.f90:54-225`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fition9Interp {
    /// Values `[FION, UION, PION, CVii, PDTii, PDRii]`.
    pub vals: [f64; NVALS_FITION9],
    /// Derivatives with respect to $\ln \Gamma_i$.
    pub d_dlngami: [f64; NVALS_FITION9],
}

/// Interpolated values and derivatives from [`get_fscrliq8`]
/// (`eos/private/pc_support.f90:228-307`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fscrliq8Interp {
    /// Values `[FSCR, USCR, PSCR, CVSCR, PDTSCR, PDRSCR]`.
    pub fval: [f64; NVALS_FSCRLIQ8],
    /// Partial derivatives $\partial / \partial \ln r_s$.
    pub df_dln_rs: [f64; NVALS_FSCRLIQ8],
    /// Partial derivatives $\partial / \partial \ln \Gamma_e$.
    pub df_dln_game: [f64; NVALS_FSCRLIQ8],
}

/// Evaluates the classical one-component plasma ion liquid Coulomb fit
/// `FITION9(GAMI)` verbatim (`eos/private/pc_support.f90:997-1040`).
#[must_use]
pub fn fition9(gami: f64) -> Fition9Output {
    const A1: f64 = -0.907347;
    const A2: f64 = 0.62849;
    const C1: f64 = 0.004500;
    const G1: f64 = 170.0;
    const C2: f64 = -8.4e-5;
    const G2: f64 = 0.0037;
    const SQ32: f64 = 0.8660254038;

    let a3 = -SQ32 - A1 / A2.sqrt();
    let sqg = gami.sqrt();
    let f0 = A1
        * ((gami * (A2 + gami)).sqrt()
            - A2 * log((gami / A2).sqrt() + (1.0 + gami / A2).sqrt()))
        + 2.0 * a3 * (sqg - atan(sqg));
    let u0 = pow3(sqg) * (A1 / (A2 + gami).sqrt() + a3 / (1.0 + gami));
    let uion = u0
        + C1 * gami * gami / (G1 + gami)
        + C2 * gami * gami / (G2 + gami * gami);
    let fion = f0
        + C1 * (gami - G1 * log(1.0 + gami / G1))
        + C2 / 2.0 * log(1.0 + gami * gami / G2);
    let cvii = -0.5
        * pow3(sqg)
        * (A1 * A2 / pow3((A2 + gami).sqrt())
            + a3 * (1.0 - gami) / pow2(1.0 + gami))
        - gami
            * gami
            * (C1 * G1 / pow2(G1 + gami)
                + C2 * (G2 - gami * gami) / pow2(G2 + gami * gami));
    let pion = uion / 3.0;
    let pdrii = (4.0 * uion - cvii) / 9.0;
    let pdtii = cvii / 3.0;
    Fition9Output {
        fion,
        uion,
        pion,
        cvii,
        pdtii,
        pdrii,
    }
}

/// Cached 1D piecewise-monotonic cubic spline table built by [`build_fition9_data`]
/// (`eos/private/pc_support.f90:175-223`).
#[derive(Debug, Clone)]
pub struct Fition9Table {
    ln_gami_min: f64,
    ln_gami_max: f64,
    dln_gami: f64,
    n_ln_gami: usize,
    coeffs: Vec<Vec<[f64; 4]>>,
}

static FITION9_STRICT: OnceLock<Fition9Table> = OnceLock::new();
static FITION9_FAST: OnceLock<Fition9Table> = OnceLock::new();

/// Builds the 6-channel 1D piecewise-monotonic spline table for `get_FITION9`
/// (`eos/private/pc_support.f90:89-92, 175-223`).
///
/// # Errors
/// Returns [`EosError::InvalidState`] if `interp_pm` fails.
pub fn build_fition9_data() -> Result<Fition9Table, EosError> {
    let ln_gami_min = FITION9_LOG_GAMI_MIN * LN10;
    let ln_gami_max = FITION9_LOG_GAMI_MAX * LN10;
    let dln_gami = FITION9_DLOG_GAMI * LN10;
    let n_ln_gami = ((ln_gami_max - ln_gami_min) / dln_gami + 1.0) as usize;

    let mut ln_gamis = vec![0.0_f64; n_ln_gami];
    for (j, slot) in ln_gamis[..n_ln_gami - 1].iter_mut().enumerate() {
        *slot = ln_gami_min + (j as f64) * dln_gami;
    }
    ln_gamis[n_ln_gami - 1] = ln_gami_max;

    let mut raw = vec![vec![0.0_f64; n_ln_gami]; NVALS_FITION9];
    for (j, &ln_g) in ln_gamis.iter().enumerate() {
        let gami = exp(ln_g);
        let out = fition9(gami);
        raw[0][j] = out.fion;
        raw[1][j] = out.uion;
        raw[2][j] = out.pion;
        raw[3][j] = out.cvii;
        raw[4][j] = out.pdtii;
        raw[5][j] = out.pdrii;
    }

    let mut coeffs = Vec::with_capacity(NVALS_FITION9);
    for slice in &raw {
        let c = interp_pm(&ln_gamis, slice).map_err(|e| {
            EosError::InvalidState {
                context: "build_FITION9_data",
                detail: e.to_string(),
            }
        })?;
        coeffs.push(c);
    }

    Ok(Fition9Table {
        ln_gami_min,
        ln_gami_max,
        dln_gami,
        n_ln_gami,
        coeffs,
    })
}

/// Evaluates interpolated `FITION9` values and derivatives via the cached
/// 1D spline table (`eos/private/pc_support.f90:54-171`).
///
/// Returns `Ok(None)` (`skip = true`) if $\ln \Gamma_i$ lies outside
/// `[lnGAMI_min, lnGAMI_max]`.
///
/// # Errors
/// Propagates [`build_fition9_data`] initialization errors.
pub fn get_fition9(gami: f64) -> Result<Option<Fition9Interp>, EosError> {
    let table = match numerics_mode() {
        NumericsMode::Strict => {
            if let Some(t) = FITION9_STRICT.get() {
                t
            } else {
                let built = build_fition9_data()?;
                FITION9_STRICT.get_or_init(|| built)
            }
        }
        NumericsMode::Fast => {
            if let Some(t) = FITION9_FAST.get() {
                t
            } else {
                let built = build_fition9_data()?;
                FITION9_FAST.get_or_init(|| built)
            }
        }
    };

    let ln_gami = log(gami);
    if ln_gami < table.ln_gami_min || ln_gami > table.ln_gami_max {
        return Ok(None);
    }

    let raw_k = fortran_cvttsd2si(
        (ln_gami - table.ln_gami_min) / table.dln_gami + 1.0e-4,
    ) + 1;
    let (k_old_1b, xk_old) = if raw_k < 1 || (raw_k as usize) >= table.n_ln_gami
    {
        if raw_k < 1 {
            (1_usize, table.ln_gami_min)
        } else {
            let k = table.n_ln_gami - 1;
            (k, table.ln_gami_min + ((k - 1) as f64) * table.dln_gami)
        }
    } else {
        let k = raw_k as usize;
        (k, table.ln_gami_min + ((k - 1) as f64) * table.dln_gami)
    };
    let k0 = k_old_1b - 1;
    let delta = ln_gami - xk_old;

    let mut vals = [0.0_f64; NVALS_FITION9];
    let mut d_dlngami = [0.0_f64; NVALS_FITION9];
    for v in 0..NVALS_FITION9 {
        let [c0, c1, c2, c3] = table.coeffs[v][k0];
        vals[v] = c0 + delta * (c1 + delta * (c2 + delta * c3));
        d_dlngami[v] = c1 + 2.0 * delta * (c2 + 1.5 * delta * c3);
    }
    Ok(Some(Fition9Interp { vals, d_dlngami }))
}

/// Upstream `load_eosPC_support_Info::failed` helper
/// (`eos/private/pc_support.f90:815-820`).
///
/// # Errors
/// Returns [`EosError::InvalidState`] when `ierr != 0`.
pub fn load_eos_pc_support_failed(
    ierr: i32,
    msg: &str,
) -> Result<(), EosError> {
    if ierr == 0 {
        return Ok(());
    }
    Err(EosError::InvalidState {
        context: "load_eosPC_support_Info::failed",
        detail: format!(
            "load_eosPC_support_Info failed: {} (ierr={ierr})",
            msg.trim()
        ),
    })
}

/// Metadata descriptor and 4-moment bicubic coefficient table for an
/// `eosPC_Support_Info` cache (`eos/public/eos_def.f90:388-396`,
/// `eos/private/pc_support.f90:904-993`).
#[derive(Debug, Clone)]
pub struct PcSupportTable {
    /// Nuclear charge (`0` for `EXCOR7`, `1..=max_el_z` for `FSCRliq8`).
    pub zion: i32,
    /// Number of $\ln r_s$ nodes.
    pub n_ln_rs: usize,
    /// Number of $\ln \Gamma_e$ nodes.
    pub n_ln_game: usize,
    /// Number of tabulated variables (`7` for `EXCOR7`, `6` for `FSCRliq8`).
    pub nvals: usize,
    /// Minimum $\ln r_s$.
    pub ln_rs_min: f64,
    /// Maximum $\ln r_s$.
    pub ln_rs_max: f64,
    /// Step $\Delta \ln r_s$.
    pub dln_rs: f64,
    /// Minimum $\ln \Gamma_e$.
    pub ln_game_min: f64,
    /// Maximum $\ln \Gamma_e$.
    pub ln_game_max: f64,
    /// Step $\Delta \ln \Gamma_e$.
    pub dln_game: f64,
    /// Flattened `(4, nvals, n_ln_rs, n_ln_game)` bicubic moments.
    pub tbl1: Vec<f64>,
}

fn read_fortran_record<R: Read>(
    reader: &mut R,
    context: &'static str,
) -> Result<Vec<u8>, EosError> {
    let mut marker = [0u8; 4];
    reader
        .read_exact(&mut marker)
        .map_err(|e| EosError::TableIo {
            context,
            detail: e.to_string(),
        })?;
    let len = u32::from_le_bytes(marker) as usize;
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf).map_err(|e| EosError::TableIo {
        context,
        detail: e.to_string(),
    })?;
    let mut trail = [0u8; 4];
    reader
        .read_exact(&mut trail)
        .map_err(|e| EosError::TableIo {
            context,
            detail: e.to_string(),
        })?;
    if trail != marker {
        return Err(EosError::TableIo {
            context,
            detail: String::from("Fortran record marker mismatch"),
        });
    }
    Ok(buf)
}

/// Reads an unformatted Fortran `.bin` `eosPC_support` cache file into `fq`
/// (`eos/private/pc_support.f90:904-993`).
///
/// # Errors
/// Returns [`EosError::TableIo`] on I/O failure or header/size mismatch within
/// `tiny = 1e-10`.
pub fn read_pc_cache(
    fq: &mut PcSupportTable,
    cache_fname: &Path,
) -> Result<(), EosError> {
    const TINY: f64 = 1.0e-10;
    const CTX: &str = "pc_support::Read_Cache";

    let file =
        std::fs::File::open(cache_fname).map_err(|e| EosError::TableIo {
            context: CTX,
            detail: format!("{}: {e}", cache_fname.display()),
        })?;
    let mut reader = BufReader::with_capacity(256 * 1024, file);
    let hdr = read_fortran_record(&mut reader, CTX)?;
    if hdr.len() < 60 {
        return Err(EosError::TableIo {
            context: CTX,
            detail: format!("short PC cache header: {} bytes", hdr.len()),
        });
    }
    let i32_at = |off: usize| -> i32 {
        i32::from_le_bytes(hdr[off..off + 4].try_into().unwrap_or([0; 4]))
    };
    let f64_at = |off: usize| -> f64 {
        f64::from_le_bytes(hdr[off..off + 8].try_into().unwrap_or([0; 8]))
    };

    let zion_in = i32_at(0);
    let n_ln_game_in = i32_at(4) as usize;
    let ln_game_min_in = f64_at(8);
    let ln_game_max_in = f64_at(16);
    let dln_game_in = f64_at(24);
    let n_ln_rs_in = i32_at(32) as usize;
    let ln_rs_min_in = f64_at(36);
    let ln_rs_max_in = f64_at(44);
    let dln_rs_in = f64_at(52);

    let mut bad = Vec::new();
    if fq.zion != zion_in {
        bad.push("Zion");
    }
    if fq.n_ln_rs != n_ln_rs_in {
        bad.push("nlnRS");
    }
    if fq.n_ln_game != n_ln_game_in {
        bad.push("nlnGAME");
    }
    if (fq.ln_game_min - ln_game_min_in).abs() > TINY {
        bad.push("eos_lnGAME_min");
    }
    if (fq.ln_game_max - ln_game_max_in).abs() > TINY {
        bad.push("eos_lnGAME_max");
    }
    if (fq.dln_game - dln_game_in).abs() > TINY {
        bad.push("eos_dlnGAME");
    }
    if (fq.ln_rs_min - ln_rs_min_in).abs() > TINY {
        bad.push("eos_lnRS_min");
    }
    if (fq.ln_rs_max - ln_rs_max_in).abs() > TINY {
        bad.push("eos_lnRS_max");
    }
    if (fq.dln_rs - dln_rs_in).abs() > TINY {
        bad.push("eos_dlnRS");
    }
    if !bad.is_empty() {
        return Err(EosError::TableIo {
            context: CTX,
            detail: format!("read cache failed for {}", bad.join(", ")),
        });
    }

    let payload = read_fortran_record(&mut reader, CTX)?;
    let expected_floats = 4 * fq.nvals * fq.n_ln_rs * fq.n_ln_game;
    if payload.len() != expected_floats * 8 {
        return Err(EosError::TableIo {
            context: CTX,
            detail: format!(
                "read cache file failed 2: expected {} bytes, got {}",
                expected_floats * 8,
                payload.len()
            ),
        });
    }
    fq.tbl1.resize(expected_floats, 0.0);
    for (idx, chunk) in payload.as_chunks::<8>().0.iter().enumerate() {
        fq.tbl1[idx] = f64::from_le_bytes(*chunk);
    }
    Ok(())
}

fn write_fortran_record<W: std::io::Write>(
    writer: &mut W,
    data: &[u8],
    context: &'static str,
) -> Result<(), EosError> {
    let len = (data.len() as u32).to_le_bytes();
    let io_err = |e: std::io::Error| EosError::TableIo {
        context,
        detail: e.to_string(),
    };
    writer.write_all(&len).map_err(io_err)?;
    writer.write_all(data).map_err(io_err)?;
    writer.write_all(&len).map_err(io_err)?;
    Ok(())
}

/// Writes an unformatted Fortran `.bin` `eosPC_support` cache file (`eos/private/pc_support.f90:778-789`).
pub fn write_pc_cache(
    fq: &PcSupportTable,
    cache_fname: &Path,
) -> Result<(), EosError> {
    const CTX: &str = "pc_support::write_pc_cache";
    if let Some(parent) = cache_fname.parent() {
        std::fs::create_dir_all(parent).map_err(|e| EosError::TableIo {
            context: CTX,
            detail: format!("{}: {e}", parent.display()),
        })?;
    }
    let file =
        std::fs::File::create(cache_fname).map_err(|e| EosError::TableIo {
            context: CTX,
            detail: format!("{}: {e}", cache_fname.display()),
        })?;
    let mut writer = BufWriter::with_capacity(256 * 1024, file);
    let mut hdr = Vec::with_capacity(60);
    hdr.extend_from_slice(&fq.zion.to_le_bytes());
    hdr.extend_from_slice(&(fq.n_ln_game as i32).to_le_bytes());
    hdr.extend_from_slice(&fq.ln_game_min.to_le_bytes());
    hdr.extend_from_slice(&fq.ln_game_max.to_le_bytes());
    hdr.extend_from_slice(&fq.dln_game.to_le_bytes());
    hdr.extend_from_slice(&(fq.n_ln_rs as i32).to_le_bytes());
    hdr.extend_from_slice(&fq.ln_rs_min.to_le_bytes());
    hdr.extend_from_slice(&fq.ln_rs_max.to_le_bytes());
    hdr.extend_from_slice(&fq.dln_rs.to_le_bytes());
    write_fortran_record(&mut writer, &hdr, CTX)?;

    let mut payload = Vec::with_capacity(fq.tbl1.len() * 8);
    for &val in &fq.tbl1 {
        payload.extend_from_slice(&val.to_le_bytes());
    }
    write_fortran_record(&mut writer, &payload, CTX)?;
    writer.flush().map_err(|e| EosError::TableIo {
        context: CTX,
        detail: e.to_string(),
    })
}

/// Zeroes any `NaN`/`Inf` entries in a `PC` bicubic moment buffer
/// (`Check_Interpolation_Data`, `eos/private/pc_support.f90:800-813`).
pub fn check_interpolation_data(tbl1: &mut [f64]) {
    for val in tbl1.iter_mut() {
        if is_bad(*val) {
            *val = 0.0;
        }
    }
}

pub(crate) fn fit_pc_bicubic_slice(
    ln_rs_grid: &[f64],
    ln_game_grid: &[f64],
    z_slice: &[f64],
    context: &'static str,
) -> Result<Vec<[f64; 4]>, EosError> {
    let (coeffs, _, _) = interp_mkbicub_db(
        ln_rs_grid,
        ln_game_grid,
        z_slice,
        BicubicBc::NotAKnot,
        &[],
        BicubicBc::NotAKnot,
        &[],
        BicubicBc::NotAKnot,
        &[],
        BicubicBc::NotAKnot,
        &[],
    )
    .map_err(|e| EosError::InvalidState {
        context,
        detail: format!("interp_mkbicub_db error: {e}"),
    })?;
    Ok(coeffs)
}

/// Constructs the flat `(4, nvals, n_ln_rs, n_ln_game)` `PC` bicubic moment
/// array from raw variable grids (`Make_Interpolation_Data`,
/// `eos/private/pc_support.f90:825-901`).
pub fn make_interpolation_data(
    nvals: usize,
    ln_rs_grid: &[f64],
    ln_game_grid: &[f64],
    raw_vars: &[Vec<f64>],
) -> Result<Vec<f64>, EosError> {
    const CTX: &str = "Make_Interpolation_Data";
    let n_ln_rs = ln_rs_grid.len();
    let n_ln_game = ln_game_grid.len();
    let ngrid = n_ln_rs * n_ln_game;
    if raw_vars.len() != nvals {
        return Err(EosError::InvalidState {
            context: CTX,
            detail: format!("raw_vars len {} != nvals {nvals}", raw_vars.len()),
        });
    }
    let mut tbl1 = vec![0.0_f64; 4 * nvals * ngrid];
    for (v, z_slice) in raw_vars.iter().enumerate() {
        if z_slice.len() != ngrid {
            return Err(EosError::InvalidState {
                context: CTX,
                detail: format!(
                    "raw_vars[{v}] len {} != ngrid {ngrid}",
                    z_slice.len()
                ),
            });
        }
        let coeffs =
            fit_pc_bicubic_slice(ln_rs_grid, ln_game_grid, z_slice, CTX)?;
        for i in 0..n_ln_rs {
            for j in 0..n_ln_game {
                let c4 = coeffs[i * n_ln_game + j];
                let base = ((j * n_ln_rs + i) * nvals + v) * 4;
                tbl1[base..base + 4].copy_from_slice(&c4);
            }
        }
    }
    Ok(tbl1)
}

pub(crate) fn build_pc_axis_grid(
    n: usize,
    min_v: f64,
    max_v: f64,
    dv: f64,
) -> Vec<f64> {
    let mut grid = vec![0.0_f64; n];
    if n == 0 {
        return grid;
    }
    grid[0] = min_v;
    for i in 1..(n - 1) {
        grid[i] = grid[i - 1] + dv;
    }
    grid[n - 1] = max_v;
    grid
}

pub(crate) fn parse_line_doubles(
    line: &str,
    context: &'static str,
) -> Result<Vec<f64>, EosError> {
    line.split_whitespace()
        .map(|tok| {
            str_to_double(tok).map_err(|e| EosError::TableIo {
                context,
                detail: format!("bad float '{tok}': {e}"),
            })
        })
        .collect()
}

static FSCRLIQ8_STRICT: OnceLock<Mutex<Vec<Option<PcSupportTable>>>> =
    OnceLock::new();
static FSCRLIQ8_FAST: OnceLock<Mutex<Vec<Option<PcSupportTable>>>> =
    OnceLock::new();

fn build_fscrliq8_support_table(
    i_zion: usize,
) -> Result<PcSupportTable, EosError> {
    let n_ln_rs = EXCOR7_N_LN_RS;
    let n_ln_game = EXCOR7_N_LN_GAME;
    let ln_rs_min = EXCOR7_LOG_RS_MIN * LN10;
    let ln_rs_max = EXCOR7_LOG_RS_MAX * LN10;
    let dln_rs = EXCOR7_DLOG_RS * LN10;
    let ln_game_min = EXCOR7_LOG_GAME_MIN * LN10;
    let ln_game_max = EXCOR7_LOG_GAME_MAX * LN10;
    let dln_game = EXCOR7_DLOG_GAME * LN10;

    let ln_rs_grid = build_pc_axis_grid(n_ln_rs, ln_rs_min, ln_rs_max, dln_rs);
    let ln_game_grid =
        build_pc_axis_grid(n_ln_game, ln_game_min, ln_game_max, dln_game);

    let game_vals: Vec<f64> = (0..n_ln_game)
        .map(|j| exp10(EXCOR7_LOG_GAME_MIN + (j as f64) * EXCOR7_DLOG_GAME))
        .collect();

    let ngrid = n_ln_rs * n_ln_game;
    let mut raw = vec![vec![0.0_f64; ngrid]; NVALS_FSCRLIQ8];
    let zion = i_zion as f64;
    for i in 0..n_ln_rs {
        let rs = exp10(EXCOR7_LOG_RS_MIN + (i as f64) * EXCOR7_DLOG_RS);
        let off = i * n_ln_game;
        for (j, &game) in game_vals.iter().enumerate() {
            let vals = fscrliq8_table_point(rs, game, zion)?;
            for v in 0..NVALS_FSCRLIQ8 {
                raw[v][off + j] = vals[v];
            }
        }
    }

    let mut tbl1 = make_interpolation_data(
        NVALS_FSCRLIQ8,
        &ln_rs_grid,
        &ln_game_grid,
        &raw,
    )?;
    check_interpolation_data(&mut tbl1);

    Ok(PcSupportTable {
        zion: i_zion as i32,
        n_ln_rs,
        n_ln_game,
        nvals: NVALS_FSCRLIQ8,
        ln_rs_min,
        ln_rs_max,
        dln_rs,
        ln_game_min,
        ln_game_max,
        dln_game,
        tbl1,
    })
}

fn locate_pc_axis(
    mut val: f64,
    n: usize,
    v_min: f64,
    dv: f64,
) -> (usize, f64, f64, f64) {
    let iq = fortran_cvttsd2si((val - v_min) / dv + 1.0e-4) + 1;
    let (iq_1b, v0, v1) = if iq < 1 || (iq as usize) >= n {
        if iq < 1 {
            let v0 = v_min;
            val = v0;
            (1_usize, v0, v0 + dv)
        } else {
            let k = n - 1;
            let v0 = v_min + ((k - 1) as f64) * dv;
            let v1 = v0 + dv;
            val = v1;
            (k, v0, v1)
        }
    } else {
        let k = iq as usize;
        let v0 = v_min + ((k - 1) as f64) * dv;
        (k, v0, v0 + dv)
    };
    (iq_1b - 1, v0, val, v1)
}

fn eval_pc_support_table(
    tbl: &PcSupportTable,
    rs: f64,
    game: f64,
) -> Option<Fscrliq8Interp> {
    let ln_rs = log(rs);
    let ln_game = log(game);
    if ln_rs < tbl.ln_rs_min
        || ln_rs > tbl.ln_rs_max
        || ln_game < tbl.ln_game_min
        || ln_game > tbl.ln_game_max
    {
        return None;
    }

    let (i_rs, x0, xget, x1) =
        locate_pc_axis(ln_rs, tbl.n_ln_rs, tbl.ln_rs_min, tbl.dln_rs);
    let (j_game, y0, yget, y1) =
        locate_pc_axis(ln_game, tbl.n_ln_game, tbl.ln_game_min, tbl.dln_game);

    let hx = x1 - x0;
    let hxi = 1.0 / hx;
    let hx2 = hx * hx;
    let xp = (xget - x0) * hxi;
    let xpi = 1.0 - xp;
    let xp2 = xp * xp;
    let xpi2 = xpi * xpi;
    let cx = xp * (xp2 - 1.0);
    let cxi = xpi * (xpi2 - 1.0);
    let cxd = 3.0 * xp2 - 1.0;
    let cxdi = -3.0 * xpi2 + 1.0;

    let hy = y1 - y0;
    let hyi = 1.0 / hy;
    let hy2 = hy * hy;
    let yp = (yget - y0) * hyi;
    let ypi = 1.0 - yp;
    let yp2 = yp * yp;
    let ypi2 = ypi * ypi;
    let cy = yp * (yp2 - 1.0);
    let cyi = ypi * (ypi2 - 1.0);
    let cyd = 3.0 * yp2 - 1.0;
    let cydi = -3.0 * ypi2 + 1.0;

    let sixth_hx2 = ONE_SIXTH * hx2;
    let sixth_hy2 = ONE_SIXTH * hy2;
    let z36th_hx2_hy2 = sixth_hx2 * sixth_hy2;
    let sixth_hx = ONE_SIXTH * hx;
    let sixth_hxi_hy2 = ONE_SIXTH * hxi * hy2;
    let z36th_hx_hy2 = sixth_hx * sixth_hy2;
    let sixth_hx2_hyi = sixth_hx2 * hyi;
    let sixth_hy = ONE_SIXTH * hy;
    let z36th_hx2_hy = sixth_hx2 * sixth_hy;

    let nx = tbl.n_ln_rs;
    let nv = tbl.nvals;
    let c_at = |m0: usize, k: usize, ii: usize, jj: usize| -> f64 {
        tbl.tbl1[((jj * nx + ii) * nv + k) * 4 + m0]
    };

    let mut fval = [0.0_f64; NVALS_FSCRLIQ8];
    let mut df_dln_rs = [0.0_f64; NVALS_FSCRLIQ8];
    let mut df_dln_game = [0.0_f64; NVALS_FSCRLIQ8];

    for k in 0..NVALS_FSCRLIQ8 {
        let f1_ij = c_at(0, k, i_rs, j_game);
        let f2_ij = c_at(1, k, i_rs, j_game);
        let f3_ij = c_at(2, k, i_rs, j_game);
        let f4_ij = c_at(3, k, i_rs, j_game);
        let f1_ip1_j = c_at(0, k, i_rs + 1, j_game);
        let f2_ip1_j = c_at(1, k, i_rs + 1, j_game);
        let f3_ip1_j = c_at(2, k, i_rs + 1, j_game);
        let f4_ip1_j = c_at(3, k, i_rs + 1, j_game);
        let f1_i_jp1 = c_at(0, k, i_rs, j_game + 1);
        let f2_i_jp1 = c_at(1, k, i_rs, j_game + 1);
        let f3_i_jp1 = c_at(2, k, i_rs, j_game + 1);
        let f4_i_jp1 = c_at(3, k, i_rs, j_game + 1);
        let f1_ip1_jp1 = c_at(0, k, i_rs + 1, j_game + 1);
        let f2_ip1_jp1 = c_at(1, k, i_rs + 1, j_game + 1);
        let f3_ip1_jp1 = c_at(2, k, i_rs + 1, j_game + 1);
        let f4_ip1_jp1 = c_at(3, k, i_rs + 1, j_game + 1);

        fval[k] = xpi * (ypi * f1_ij + yp * f1_i_jp1)
            + xp * (ypi * f1_ip1_j + yp * f1_ip1_jp1)
            + sixth_hx2
                * (cxi * (ypi * f2_ij + yp * f2_i_jp1)
                    + cx * (ypi * f2_ip1_j + yp * f2_ip1_jp1))
            + sixth_hy2
                * (xpi * (cyi * f3_ij + cy * f3_i_jp1)
                    + xp * (cyi * f3_ip1_j + cy * f3_ip1_jp1))
            + z36th_hx2_hy2
                * (cxi * (cyi * f4_ij + cy * f4_i_jp1)
                    + cx * (cyi * f4_ip1_j + cy * f4_ip1_jp1));

        df_dln_rs[k] = hxi
            * (-(ypi * f1_ij + yp * f1_i_jp1)
                + (ypi * f1_ip1_j + yp * f1_ip1_jp1))
            + sixth_hx
                * (cxdi * (ypi * f2_ij + yp * f2_i_jp1)
                    + cxd * (ypi * f2_ip1_j + yp * f2_ip1_jp1))
            + sixth_hxi_hy2
                * (-(cyi * f3_ij + cy * f3_i_jp1)
                    + (cyi * f3_ip1_j + cy * f3_ip1_jp1))
            + z36th_hx_hy2
                * (cxdi * (cyi * f4_ij + cy * f4_i_jp1)
                    + cxd * (cyi * f4_ip1_j + cy * f4_ip1_jp1));

        df_dln_game[k] = hyi
            * (xpi * (-f1_ij + f1_i_jp1) + xp * (-f1_ip1_j + f1_ip1_jp1))
            + sixth_hx2_hyi
                * (cxi * (-f2_ij + f2_i_jp1) + cx * (-f2_ip1_j + f2_ip1_jp1))
            + sixth_hy
                * (xpi * (cydi * f3_ij + cyd * f3_i_jp1)
                    + xp * (cydi * f3_ip1_j + cyd * f3_ip1_jp1))
            + z36th_hx2_hy
                * (cxi * (cydi * f4_ij + cyd * f4_i_jp1)
                    + cx * (cydi * f4_ip1_j + cyd * f4_ip1_jp1));
    }

    Some(Fscrliq8Interp {
        fval,
        df_dln_rs,
        df_dln_game,
    })
}

/// Evaluates `get_FSCRliq8(iZion, RS, GAME)` against cached bicubic
/// electron-ion screening tables (`eos/private/pc_support.f90:228-307`).
///
/// Returns `Ok(None)` (`skip = true`) when `(ln RS, ln GAME)` falls outside the
/// table bounds.
///
/// # Errors
/// Returns [`EosError::InvalidState`] if `i_zion < 1 || i_zion > MAX_EL_Z` or
/// table construction fails.
pub fn get_fscrliq8(
    i_zion: i32,
    rs: f64,
    game: f64,
) -> Result<Option<Fscrliq8Interp>, EosError> {
    if i_zion < 1 || (i_zion as usize) > MAX_EL_Z {
        return Err(EosError::InvalidState {
            context: "get_FSCRliq8",
            detail: format!(
                "invalid value for Z ion in get_FSCRliq8: {i_zion}"
            ),
        });
    }
    let idx = (i_zion as usize) - 1;
    let lock = match numerics_mode() {
        NumericsMode::Strict => {
            FSCRLIQ8_STRICT.get_or_init(|| Mutex::new(vec![None; MAX_EL_Z]))
        }
        NumericsMode::Fast => {
            FSCRLIQ8_FAST.get_or_init(|| Mutex::new(vec![None; MAX_EL_Z]))
        }
    };
    let mut guard = lock
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if guard[idx].is_none() {
        guard[idx] = Some(build_fscrliq8_support_table(i_zion as usize)?);
    }
    let tbl = guard[idx].as_ref().ok_or_else(|| EosError::InvalidState {
        context: "get_FSCRliq8",
        detail: String::from("missing FSCRliq8 table entry"),
    })?;
    Ok(eval_pc_support_table(tbl, rs, game))
}

#[cfg(test)]
mod tests {
    use super::{
        check_interpolation_data, fition9, get_fition9, get_fscrliq8,
        load_eos_pc_support_failed, make_interpolation_data, read_pc_cache,
        PcSupportTable,
    };
    use crate::pc::excor_table::load_eos_pc_support_info;
    use std::io::Write as _;

    fn write_rec(buf: &mut Vec<u8>, data: &[u8]) {
        let len = (data.len() as u32).to_le_bytes();
        buf.extend_from_slice(&len);
        buf.extend_from_slice(data);
        buf.extend_from_slice(&len);
    }

    #[test]
    fn smoke_pc_support_unwired() {
        let raw = fition9(1.0);
        assert!(raw.fion.is_finite() && raw.pdtii.is_finite());

        let interp = get_fition9(1.0).unwrap().unwrap();
        assert!((interp.vals[0] - raw.fion).abs() < 1.0e-6);
        assert!(get_fition9(1.0e-5).unwrap().is_none());

        assert!(load_eos_pc_support_failed(0, "ok").is_ok());
        assert!(load_eos_pc_support_failed(1, "bad").is_err());

        assert!(get_fscrliq8(0, 0.1, 1.0).is_err());
        let scr = get_fscrliq8(1, 0.1, 1.0).unwrap().unwrap();
        assert!(scr.fval.iter().all(|v| v.is_finite()));
        assert!(get_fscrliq8(1, 100.0, 1.0).unwrap().is_none());

        let mut fq = PcSupportTable {
            zion: 6,
            n_ln_rs: 1,
            n_ln_game: 1,
            nvals: 6,
            ln_rs_min: -1.0,
            ln_rs_max: -1.0,
            dln_rs: 0.1,
            ln_game_min: 0.0,
            ln_game_max: 0.0,
            dln_game: 0.1,
            tbl1: Vec::new(),
        };
        let mut hdr = Vec::new();
        hdr.extend_from_slice(&6_i32.to_le_bytes());
        hdr.extend_from_slice(&1_i32.to_le_bytes());
        hdr.extend_from_slice(&0.0_f64.to_le_bytes());
        hdr.extend_from_slice(&0.0_f64.to_le_bytes());
        hdr.extend_from_slice(&0.1_f64.to_le_bytes());
        hdr.extend_from_slice(&1_i32.to_le_bytes());
        hdr.extend_from_slice(&(-1.0_f64).to_le_bytes());
        hdr.extend_from_slice(&(-1.0_f64).to_le_bytes());
        hdr.extend_from_slice(&0.1_f64.to_le_bytes());

        let mut payload = vec![0u8; 4 * 6 * 8];
        payload[0..8].copy_from_slice(&3.5_f64.to_le_bytes());
        let mut bytes = Vec::new();
        write_rec(&mut bytes, &hdr);
        write_rec(&mut bytes, &payload);
        let tmp = std::env::temp_dir().join("spyres_pc_cache_smoke.bin");
        let mut f = std::fs::File::create(&tmp).unwrap();
        f.write_all(&bytes).unwrap();
        drop(f);
        read_pc_cache(&mut fq, &tmp).unwrap();
        assert_eq!(fq.tbl1[0], 3.5);
        let _ = std::fs::remove_file(&tmp);

        let rs_grid = [0.0, 0.1, 0.2, 0.3];
        let g_grid = [0.0, 0.1, 0.2, 0.3];
        let raw_vars = vec![vec![1.0_f64; 16]];
        let mut tbl1 = make_interpolation_data(1, &rs_grid, &g_grid, &raw_vars)
            .expect("make_interpolation_data succeeds");
        tbl1[0] = f64::NAN;
        check_interpolation_data(&mut tbl1);
        assert_eq!(tbl1[0], 0.0);
    }

    #[test]
    fn test_load_eos_pc_support_info_roundtrip_and_zion_check() {
        use std::fmt::Write as _;

        let base = std::env::temp_dir().join(format!(
            "spyres_pc_support_rt_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let sup_dir = base.join("eosPC_support_data");
        std::fs::create_dir_all(&sup_dir).expect("create support dir");

        let mut data = String::new();
        data.push_str("num logRS logRS min ...\n");
        data.push_str(
            " 4 -1.0 0.0 0.3333333333333333 4 -1.0 0.0 0.3333333333333333 6\n",
        );
        data.push('\n');
        for i in 0..4 {
            let log_rs = -1.0 + (i as f64) * 0.3333333333333333;
            data.push_str("       logRS\n");
            let _ = writeln!(data, "  {log_rs:.6}");
            data.push('\n');
            data.push_str("logGAME cols\n");
            for j in 0..4 {
                let log_game = -1.0 + (j as f64) * 0.3333333333333333;
                let _ = writeln!(
                    data,
                    "{log_game} 1.0D+00 2.0D+00 3.0D+00 4.0D+00 5.0D+00 6.0D+00"
                );
            }
            data.push('\n');
            if i + 1 < 4 {
                data.push('\n');
            }
        }
        let data_path = sup_dir.join("FSCRliq8_Zion_06.data");
        std::fs::write(&data_path, &data).expect("write synthetic data");

        let tbl = load_eos_pc_support_info(6, Some(&base), None, true)
            .expect("load_eos_pc_support_info succeeds");
        assert_eq!(tbl.zion, 6);
        assert_eq!(tbl.n_ln_rs, 4);
        assert_eq!(tbl.n_ln_game, 4);
        let cache_file = sup_dir.join("cache").join("FSCRliq8_Zion_06.bin");
        assert!(cache_file.exists());

        // Reload from cache
        let cached = load_eos_pc_support_info(6, Some(&base), None, true)
            .expect("cache reload succeeds");
        assert_eq!(cached.tbl1, tbl.tbl1);

        // Zion mismatch rejects
        let bad_data = data.replace(" 6\n", " 9\n");
        std::fs::write(sup_dir.join("FSCRliq8_Zion_07.data"), bad_data)
            .expect("write bad Zion data");
        assert!(load_eos_pc_support_info(7, Some(&base), None, false).is_err());

        let _ = std::fs::remove_file(&cache_file);
        let _ = std::fs::remove_dir(sup_dir.join("cache"));
        let _ = std::fs::remove_file(&data_path);
        let _ = std::fs::remove_file(sup_dir.join("FSCRliq8_Zion_07.data"));
        let _ = std::fs::remove_dir(&sup_dir);
        let _ = std::fs::remove_dir(&base);
    }
}
