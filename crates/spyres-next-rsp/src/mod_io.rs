// SPDX-License-Identifier: GPL-3.0-or-later
//! Reader and writer for MESA `r26.4.1` ASCII `RSP` model (`.mod`) files
//! (`file_type = 32780 = 2^2 | 2^3 | 2^15`, matching `write_model.f90:70-281`
//! and `read_model.f90:27-62, 344-605`).

use std::fmt::Write as _;
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::Path;

use spyres_const::{M_SUN, R_SUN, SECYER};

use crate::envelope::EnvelopeError;
use crate::params::RspParams;
use crate::state::RspState;

/// `file_type` bit for `RSP` model files (`2^15`).
pub const RSP_MOD_BIT: u32 = 1 << 15;
/// Canonical `RSP` `.mod` file type (`bit_for_2models | bit_for_velocity | bit_for_RSP`).
pub const RSP_MOD_FILE_TYPE: u32 = (1 << 2) | (1 << 3) | RSP_MOD_BIT;

/// Parsed contents of a MESA `RSP` ASCII `.mod` file (surface-to-center order).
#[derive(Debug, Clone, PartialEq)]
pub struct RspModData {
    /// MESA version tag (e.g. `"r26.4.1"`).
    pub version_number: String,
    /// Total stellar mass (`M_sun`).
    pub m_msun: f64,
    /// Model step number.
    pub model_number: usize,
    /// Model age (`yr`).
    pub star_age_yr: f64,
    /// Initial metallicity `Z`.
    pub initial_z: f64,
    /// Number of envelope shells.
    pub n_shells: usize,
    /// Nuclear network name (e.g. `"o18_and_ne22.net"`).
    pub net_name: String,
    /// Number of composition species.
    pub species: usize,
    /// Envelope mass above the inner boundary (`g`).
    pub xmstar: f64,
    /// Inner boundary radius (`cm`).
    pub r_center: f64,
    /// Inner boundary luminosity (`erg s^-1`).
    pub l_center: f64,
    /// Surface optical-depth factor (`tau_factor`, default `1.0` if omitted).
    pub tau_factor: f64,
    /// Effective temperature (`K`).
    pub teff: f64,
    /// Total energy (`erg`).
    pub total_energy: f64,
    /// Cumulative energy conservation error (`erg`).
    pub cumulative_energy_error: f64,
    /// Cumulative retry count.
    pub num_retries: usize,
    /// Isotope names in column order (`len = species`).
    pub chem_names: Vec<String>,
    /// $\ln\rho$ per shell (`len = n_shells`).
    pub lnd: Vec<f64>,
    /// $\ln T$ per shell (`len = n_shells`).
    pub lnt: Vec<f64>,
    /// $\ln R$ at outer shell face (`len = n_shells`).
    pub lnr: Vec<f64>,
    /// Specific turbulent energy `e_t = w^2` (`erg g^-1`, `len = n_shells`).
    pub et_rsp: Vec<f64>,
    /// Specific radiation energy `e_rad` (`erg g^-1`, `len = n_shells`).
    pub erad_rsp: Vec<f64>,
    /// Face radiative flux `F_r` (`erg cm^-2 s^-1`, `len = n_shells`).
    pub fr_rsp: Vec<f64>,
    /// Total luminosity $L$ at outer face (`erg s^-1`, `len = n_shells`).
    pub lum: Vec<f64>,
    /// Fractional shell mass $\Delta m / M_{\mathrm{env}}$ (`len = n_shells`).
    pub dq: Vec<f64>,
    /// Outer face radial velocity (`cm s^-1`, `len = n_shells`).
    pub v: Vec<f64>,
    /// Species mass fractions per shell (`xa[k][s]`, `n_shells x species`).
    pub xa: Vec<Vec<f64>>,
    /// Previous model zone count from footer.
    pub prev_nz: usize,
    /// Previous model total mass (`g`) from footer.
    pub prev_mass: f64,
    /// Previous timestep (`s`) from footer.
    pub dt_sec: f64,
    /// Suggested next timestep (`s`) from footer.
    pub dt_next_sec: f64,
}

/// Returns `true` if `path` exists and its ASCII `.mod` header declares a
/// `file_type` with the `RSP` bit (`1 << 15`) set. Never panics.
#[must_use]
pub fn is_rsp_mod_file(path: &Path) -> bool {
    let Ok(file) = fs::File::open(path) else {
        return false;
    };
    let reader = BufReader::new(file);
    for line_res in reader.lines().take(32) {
        let Ok(line) = line_res else {
            return false;
        };
        let s = line.trim();
        if s.is_empty() || s.starts_with('!') {
            continue;
        }
        return s
            .split_whitespace()
            .next()
            .and_then(|tok| tok.parse::<u32>().ok())
            .is_some_and(|ft| (ft & RSP_MOD_BIT) != 0);
    }
    false
}

fn parse_fortran_f64(tok: &str, label: &str) -> Result<f64, EnvelopeError> {
    let norm = tok.trim().replace(['d', 'D'], "e");
    norm.parse::<f64>().map_err(|e| {
        EnvelopeError::InvalidInput(format!(
            "RSP .mod invalid float for {label}: {tok:?} ({e})"
        ))
    })
}

fn parse_usize(tok: &str, label: &str) -> Result<usize, EnvelopeError> {
    tok.trim().parse::<usize>().map_err(|e| {
        EnvelopeError::InvalidInput(format!(
            "RSP .mod invalid integer for {label}: {tok:?} ({e})"
        ))
    })
}

fn unquote(tok: &str) -> String {
    tok.trim()
        .trim_matches(|c| c == '\'' || c == '"')
        .to_owned()
}

fn fmt_d26_16(val: f64) -> String {
    let raw = format!("{val:.16e}");
    let Some((mant, exp_part)) = raw.split_once('e') else {
        return format!("{val:>26}");
    };
    let exp_val: i32 = exp_part.parse().unwrap_or(0);
    format!("{mant:>18}D{exp_val:+03}")
}

/// Parses a MESA ASCII `RSP` `.mod` file (`file_type` with bit `1 << 15`).
///
/// # Errors
/// Returns [`EnvelopeError`] on I/O failure, non-`RSP` file type, missing
/// required header/footer entries, or malformed zone rows.
#[allow(clippy::too_many_lines)]
pub fn read_rsp_mod(path: &Path) -> Result<RspModData, EnvelopeError> {
    let text = fs::read_to_string(path).map_err(|e| {
        EnvelopeError::InvalidInput(format!(
            "failed to read RSP .mod '{}': {e}",
            path.display()
        ))
    })?;
    let mut lines = text.lines().enumerate();

    // 1. Locate file_type line.
    let file_type: u32 = loop {
        let Some((idx, raw)) = lines.next() else {
            return Err(EnvelopeError::InvalidInput(
                "RSP .mod missing file_type header".to_owned(),
            ));
        };
        let s = raw.split('!').next().unwrap_or("").trim();
        if s.is_empty() {
            continue;
        }
        let tok = s.split_whitespace().next().unwrap_or("");
        break tok.parse::<u32>().map_err(|e| {
            EnvelopeError::InvalidInput(format!(
                "RSP .mod bad file_type at line {}: {tok:?} ({e})",
                idx + 1
            ))
        })?;
    };
    if (file_type & RSP_MOD_BIT) == 0 {
        return Err(EnvelopeError::InvalidInput(format!(
            "not an RSP .mod file (file_type={file_type}, missing bit 32768)"
        )));
    }

    // 2. Parse header key-value lines until the `lnd` table header.
    let mut version_number = String::new();
    let mut m_msun = 0.0_f64;
    let mut model_number = 0_usize;
    let mut star_age_yr = 0.0_f64;
    let mut initial_z = 0.0_f64;
    let mut n_shells = 0_usize;
    let mut net_name = String::new();
    let mut species = 0_usize;
    let mut xmstar = 0.0_f64;
    let mut r_center = 0.0_f64;
    let mut l_center = 0.0_f64;
    let mut tau_factor = 1.0_f64;
    let mut teff = 0.0_f64;
    let mut total_energy = 0.0_f64;
    let mut cumulative_energy_error = 0.0_f64;
    let mut num_retries = 0_usize;
    let mut chem_names: Vec<String> = Vec::new();
    let mut saw_table_header = false;

    for (_, raw) in &mut lines {
        let s = raw.split('!').next().unwrap_or("").trim();
        if s.is_empty() {
            continue;
        }
        let mut toks = s.split_whitespace();
        let Some(key) = toks.next() else {
            continue;
        };
        if key == "lnd" {
            let fixed: Vec<&str> = toks.by_ref().take(8).collect();
            if fixed.len() != 8 {
                return Err(EnvelopeError::InvalidInput(format!(
                    "RSP .mod truncated column header: {s}"
                )));
            }
            chem_names = toks.map(str::to_owned).collect();
            saw_table_header = true;
            break;
        }
        let Some(val) = toks.next() else {
            continue;
        };
        match key {
            "version_number" => version_number = unquote(val),
            "M/Msun" => m_msun = parse_fortran_f64(val, key)?,
            "model_number" => model_number = parse_usize(val, key)?,
            "star_age" => star_age_yr = parse_fortran_f64(val, key)?,
            "initial_z" => initial_z = parse_fortran_f64(val, key)?,
            "n_shells" => n_shells = parse_usize(val, key)?,
            "net_name" => net_name = unquote(val),
            "species" => species = parse_usize(val, key)?,
            "xmstar" => xmstar = parse_fortran_f64(val, key)?,
            "R_center" => r_center = parse_fortran_f64(val, key)?,
            "L_center" => l_center = parse_fortran_f64(val, key)?,
            "tau_factor" => tau_factor = parse_fortran_f64(val, key)?,
            "Teff" => teff = parse_fortran_f64(val, key)?,
            "total_energy" => total_energy = parse_fortran_f64(val, key)?,
            "cumulative_energy_error" => {
                cumulative_energy_error = parse_fortran_f64(val, key)?;
            }
            "num_retries" => num_retries = parse_usize(val, key)?,
            _ => {}
        }
    }

    if !saw_table_header || n_shells == 0 || species == 0 {
        return Err(EnvelopeError::InvalidInput(format!(
            "RSP .mod incomplete header (table={saw_table_header}, \
             n_shells={n_shells}, species={species})"
        )));
    }
    if chem_names.len() != species {
        return Err(EnvelopeError::InvalidInput(format!(
            "RSP .mod species count {species} != chem_names len {}",
            chem_names.len()
        )));
    }

    // 3. Parse surface-to-center zone table.
    let mut lnd = Vec::with_capacity(n_shells);
    let mut lnt = Vec::with_capacity(n_shells);
    let mut lnr = Vec::with_capacity(n_shells);
    let mut et_rsp = Vec::with_capacity(n_shells);
    let mut erad_rsp = Vec::with_capacity(n_shells);
    let mut fr_rsp = Vec::with_capacity(n_shells);
    let mut lum = Vec::with_capacity(n_shells);
    let mut dq = Vec::with_capacity(n_shells);
    let mut v = Vec::with_capacity(n_shells);
    let mut xa = Vec::with_capacity(n_shells);

    let expected_cols = 1 + 9 + species;
    for k in 0..n_shells {
        let Some((idx, raw)) = lines.next() else {
            return Err(EnvelopeError::InvalidInput(format!(
                "RSP .mod ended early at zone {k}/{n_shells}"
            )));
        };
        let toks: Vec<&str> = raw.split_whitespace().collect();
        if toks.len() < expected_cols {
            return Err(EnvelopeError::InvalidInput(format!(
                "RSP .mod line {} has {} cols, expected {expected_cols}",
                idx + 1,
                toks.len()
            )));
        }
        lnd.push(parse_fortran_f64(toks[1], "lnd")?);
        lnt.push(parse_fortran_f64(toks[2], "lnT")?);
        lnr.push(parse_fortran_f64(toks[3], "lnR")?);
        et_rsp.push(parse_fortran_f64(toks[4], "et_RSP")?);
        erad_rsp.push(parse_fortran_f64(toks[5], "erad_RSP")?);
        fr_rsp.push(parse_fortran_f64(toks[6], "Fr_RSP")?);
        lum.push(parse_fortran_f64(toks[7], "L")?);
        dq.push(parse_fortran_f64(toks[8], "dq")?);
        v.push(parse_fortran_f64(toks[9], "v")?);
        let mut row_xa = Vec::with_capacity(species);
        for &tok in &toks[10..(10 + species)] {
            row_xa.push(parse_fortran_f64(tok, "xa")?);
        }
        xa.push(row_xa);
    }

    // 4. Parse `previous model` footer.
    let mut prev_nz = n_shells;
    let mut prev_mass = m_msun * M_SUN;
    let mut dt_sec = 0.0_f64;
    let mut dt_next_sec = 0.0_f64;
    for (_, raw) in lines {
        let s = raw.split('!').next().unwrap_or("").trim();
        if s.is_empty() || s == "previous model" {
            continue;
        }
        let toks: Vec<&str> = s.split_whitespace().collect();
        if s.starts_with("previous n_shells") && toks.len() >= 3 {
            prev_nz = parse_usize(toks[2], "previous n_shells")?;
        } else if s.starts_with("previous mass") && toks.len() >= 4 {
            prev_mass = parse_fortran_f64(toks[3], "previous mass")?;
        } else if s.starts_with("timestep (seconds)") && toks.len() >= 3 {
            dt_sec = parse_fortran_f64(toks[2], "timestep")?;
        } else if s.starts_with("dt_next (seconds)") && toks.len() >= 3 {
            dt_next_sec = parse_fortran_f64(toks[2], "dt_next")?;
        }
    }

    Ok(RspModData {
        version_number,
        m_msun,
        model_number,
        star_age_yr,
        initial_z,
        n_shells,
        net_name,
        species,
        xmstar,
        r_center,
        l_center,
        tau_factor,
        teff,
        total_energy,
        cumulative_energy_error,
        num_retries,
        chem_names,
        lnd,
        lnt,
        lnr,
        et_rsp,
        erad_rsp,
        fr_rsp,
        lum,
        dq,
        v,
        xa,
        prev_nz,
        prev_mass,
        dt_sec,
        dt_next_sec,
    })
}

fn write_rsp_header(
    out: &mut String,
    state: &RspState,
    params: &RspParams,
    net_name: &str,
    chem_count: usize,
) {
    let _ = writeln!(out, "! note: initial lines of file can contain comments");
    let _ = writeln!(out, "!");
    let _ = writeln!(
        out,
        "{RSP_MOD_FILE_TYPE:>14} -- model for mesa/star, cell boundary \
         velocities (v), RSP luminosity (L), turbulent energy (et_RSP), and \
         radiative flux (erad_RSP). cgs units. lnd=ln(density), \
         lnT=ln(temperature), lnR=ln(radius), dq=fraction of \
         xmstar=(mstar-mcenter) in cell; remaining cols are mass fractions."
    );
    let _ = writeln!(out);

    let m_msun = state.mstar / M_SUN;
    let m_core_msun = state.m_center / M_SUN;
    let r_core_rsun = state.r_center / R_SUN;
    let core_vol =
        (4.0 / 3.0) * spyres_const::PI * spyres_math::pow3(state.r_center);
    let avg_core_rho = if core_vol > 0.0 {
        state.m_center / core_vol
    } else {
        0.0
    };
    let l_core_lsun = state.l_center / spyres_const::L_SUN;
    let avg_core_eps = if state.m_center > 0.0 {
        state.l_center / state.m_center
    } else {
        0.0
    };

    let _ = writeln!(out, "{:>32}   'r26.4.1'", "version_number");
    let _ = writeln!(out, "{:>32}   {}", "M/Msun", fmt_d26_16(m_msun));
    let _ = writeln!(out, "{:>32} {:>30}", "model_number", state.model_number);
    let _ = writeln!(
        out,
        "{:>32}   {}",
        "star_age",
        fmt_d26_16(state.time_sec / SECYER)
    );
    let _ = writeln!(out, "{:>32}   {}", "initial_z", fmt_d26_16(params.z));
    let _ = writeln!(out, "{:>32} {:>30}", "n_shells", state.nz);
    let _ = writeln!(out, "{:>32}   '{net_name}'", "net_name");
    let _ = writeln!(out, "{:>32} {:>30}", "species", chem_count);
    let _ = writeln!(
        out,
        "{:>32}   {}  ! above core (g).  core mass: Msun, grams:   {} {}",
        "xmstar",
        fmt_d26_16(state.xmstar),
        fmt_d26_16(m_core_msun),
        fmt_d26_16(state.m_center)
    );
    let _ = writeln!(
        out,
        "{:>32}   {}  ! radius of core (cm).  R/Rsun, avg core density (g/cm^3):   {} {}",
        "R_center",
        fmt_d26_16(state.r_center),
        fmt_d26_16(r_core_rsun),
        fmt_d26_16(avg_core_rho)
    );
    let _ = writeln!(
        out,
        "{:>32}   {}  ! luminosity of core (erg/s). L/Lsun, avg core eps (erg/g/s):   {} {}",
        "L_center",
        fmt_d26_16(state.l_center),
        fmt_d26_16(l_core_lsun),
        fmt_d26_16(avg_core_eps)
    );
    write_rsp_energy_header(out, state);
}

fn write_rsp_energy_header(out: &mut String, state: &RspState) {
    if (state.tau_factor - 1.0).abs() > 0.0 {
        let _ = writeln!(
            out,
            "{:>32}   {}",
            "tau_factor",
            fmt_d26_16(state.tau_factor)
        );
    }
    let _ = writeln!(out, "{:>32}   {}", "Teff", fmt_d26_16(state.teff));
    for k in [
        "power_nuc_burn",
        "power_h_burn",
        "power_he_burn",
        "power_z_burn",
        "power_photo",
    ] {
        let _ = writeln!(out, "{k:>32}   {}", fmt_d26_16(0.0));
    }
    let _ =
        writeln!(out, "{:>32}   {}", "total_energy", fmt_d26_16(state.etot));
    let _ = writeln!(
        out,
        "{:>32}   {}",
        "cumulative_energy_error",
        fmt_d26_16(state.cumulative_energy_error)
    );
    if state.etot.abs() > 1.0 {
        let rel = state.cumulative_energy_error / state.etot;
        let log_rel = if rel.abs() > 0.0 {
            spyres_math::log10(rel.abs())
        } else {
            -99.0
        };
        let _ = writeln!(
            out,
            "{:>32}   {}  log_rel_run_E_err   {}",
            "cumulative_error/total_energy",
            fmt_d26_16(rel),
            fmt_d26_16(log_rel)
        );
    }
    let _ = writeln!(out, "{:>32} {:>30}", "num_retries", state.total_retries);
    let _ = writeln!(out);
}

fn write_rsp_zones_and_footer(
    out: &mut String,
    state: &RspState,
    chem_names: &[&str],
    xa: &[f64],
) {
    let fixed_cols = [
        "lnd", "lnT", "lnR", "et_RSP", "erad_RSP", "Fr_RSP", "L", "dq", "v",
    ];
    for col in fixed_cols {
        let _ = write!(out, "{col:>26} ");
    }
    for name in chem_names {
        let _ = write!(out, "{name:>26} ");
    }
    let _ = writeln!(out);

    for k in 0..state.nz {
        let lnd = spyres_math::log(state.rho[k]);
        let lnt = spyres_math::log(state.t[k]);
        let lnr = spyres_math::log(state.r[k]);
        let dq = state.dm[k] / state.xmstar;
        let _ = write!(
            out,
            "{:>5} {} {} {} {} {} {} {} {} {}",
            k + 1,
            fmt_d26_16(lnd),
            fmt_d26_16(lnt),
            fmt_d26_16(lnr),
            fmt_d26_16(state.et[k]),
            fmt_d26_16(state.erad[k]),
            fmt_d26_16(state.fr[k]),
            fmt_d26_16(state.lum[k]),
            fmt_d26_16(dq),
            fmt_d26_16(state.v[k]),
        );
        for &xk in xa {
            let _ = write!(out, " {}", fmt_d26_16(xk));
        }
        let _ = writeln!(out);
    }
    let _ = writeln!(out);
    let _ = writeln!(out, "        previous model");
    let _ = writeln!(out);
    let _ = writeln!(out, "{:>32} {:>30}", "previous n_shells", state.nz);
    let _ = writeln!(
        out,
        "{:>32}   {}",
        "previous mass (grams)",
        fmt_d26_16(state.mstar)
    );
    let _ = writeln!(
        out,
        "{:>32}   {}",
        "timestep (seconds)",
        fmt_d26_16(state.dt)
    );
    let _ = writeln!(
        out,
        "{:>32}   {}",
        "dt_next (seconds)",
        fmt_d26_16(state.dt)
    );
    let _ = writeln!(out);
}

/// Writes an `RSP` state as a MESA `r26.4.1` ASCII `.mod` file
/// (`file_type = 32780`) in surface-to-center order.
///
/// # Errors
/// Returns [`EnvelopeError`] if `chem_names.len() != xa.len()`, state arrays
/// are empty/inconsistent, or writing fails.
pub fn write_rsp_mod(
    path: &Path,
    state: &RspState,
    params: &RspParams,
    net_name: &str,
    chem_names: &[&str],
    xa: &[f64],
) -> Result<(), EnvelopeError> {
    if state.nz == 0 {
        return Err(EnvelopeError::InvalidInput(
            "cannot write RSP .mod for empty state (nz = 0)".to_owned(),
        ));
    }
    if chem_names.len() != xa.len() || chem_names.is_empty() {
        return Err(EnvelopeError::InvalidInput(format!(
            "RSP .mod chem_names len {} != xa len {}",
            chem_names.len(),
            xa.len()
        )));
    }
    if state.xmstar <= 0.0 || !state.xmstar.is_finite() {
        return Err(EnvelopeError::InvalidInput(format!(
            "RSP .mod invalid xmstar = {}",
            state.xmstar
        )));
    }

    let mut out = String::with_capacity(state.nz * 384 + 2048);
    write_rsp_header(&mut out, state, params, net_name, chem_names.len());
    write_rsp_zones_and_footer(&mut out, state, chem_names, xa);

    fs::write(path, out).map_err(|e| {
        EnvelopeError::InvalidInput(format!(
            "failed to write RSP .mod '{}': {e}",
            path.display()
        ))
    })
}
