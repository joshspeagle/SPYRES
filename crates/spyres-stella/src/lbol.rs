#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]
// SPDX-License-Identifier: GPL-3.0-or-later
//! Bolometric and band-integrated luminosities from `stella/strad/lbol.f:1-160`
//! (`#172`).

use spyres_math::glibc::{log10, pow};

use crate::constants::{CS, NFREQ};
use crate::error::StellaError;
use crate::fortran_fmt::fmt_f;
use crate::strad_state::StradState;

/// Short-wavelength cutoff (`Ushort = 3250.d0`, Angstrom; `lbol.f:121`).
const USHORT: f64 = 3250.0;
/// Long-wavelength cutoff (`Rlong = 8900.d0`, Angstrom; `lbol.f:121`).
const RLONG: f64 = 8900.0;

/// Compute `<runname>.lbol` text bytes from `<runname>.ph` (`lbol.f:122-160`).
///
/// Reuses `state.freq`, `state.freqmn`, and `state.ufreq` left by the main
/// `stradsep5tt` / `tt4strad` run.
///
/// # Errors
/// Returns [`StellaError::Parse`] if a spectrum record line is malformed or
/// shorter than the fixed `(F15.10,1X,I4,1X,E10.3,999F8.3)` columns.
pub fn compute_lbol(
    state: &StradState,
    ph_bytes: &[u8],
) -> Result<Vec<u8>, StellaError> {
    let text = std::str::from_utf8(ph_bytes).map_err(|e| {
        StellaError::Parse(format!("invalid UTF-8 in .ph: {e}"))
    })?;
    let mut lines = text.lines();
    // Skip header line (`read(50, *) filestr`, `lbol.f:125`).
    let _header = lines
        .next()
        .ok_or_else(|| StellaError::Parse("empty .ph input".to_string()))?;

    // Frequency bin boundaries (`lbol.f:126-136`).
    let mut l = 1usize;
    while l <= NFREQ && CS * 1.0e8 / (state.freqmn[l - 1] * state.ufreq) > RLONG
    {
        l += 1;
    }
    if l > NFREQ {
        return Err(StellaError::UpstreamOutOfBounds {
            routine: "LBOL",
            index: l as i64,
            issue: "#1759",
            detail: "lbol.f:127 loop walked past NFREQ searching for Rlong"
                .to_string(),
        });
    }
    let lb = l;
    while l <= NFREQ
        && CS * 1.0e8 / (state.freqmn[l - 1] * state.ufreq) > USHORT
    {
        l += 1;
    }
    if l > NFREQ {
        return Err(StellaError::UpstreamOutOfBounds {
            routine: "LBOL",
            index: l as i64,
            issue: "#1759",
            detail: "lbol.f:132 loop walked past NFREQ searching for Ushort"
                .to_string(),
        });
    }
    let lf = l - 1;

    let mut out = String::new();
    // `write(51, *) '   time          L_ubvri    L_bol    XEUV<325   IR>890'` (`lbol.f:137`).
    out.push_str("    time          L_ubvri    L_bol    XEUV<325   IR>890\n");

    let mut ttt = [0.0_f64; NFREQ];
    for (row_idx, line) in lines.enumerate() {
        if line.is_empty() {
            continue;
        }
        // `(F15.10,1X,I4,1X,E10.3,999F8.3)` (`lbol.f:139`).
        let min_len = 15 + 1 + 4 + 1 + 10 + NFREQ * 8;
        if line.len() < min_len {
            return Err(StellaError::Parse(format!(
                "lbol line {} length {} < expected {min_len}",
                row_idx + 2,
                line.len()
            )));
        }
        let t_tt: f64 = line[0..15].trim().parse().map_err(|e| {
            StellaError::Parse(format!("lbol time parse failed: {e}"))
        })?;
        let nfrus: i32 = line[16..20].trim().parse().map_err(|e| {
            StellaError::Parse(format!("lbol nfrus parse failed: {e}"))
        })?;
        let mut pos = 31usize;
        for slot in &mut ttt {
            let tok = line[pos..pos + 8].trim();
            *slot = tok.parse().map_err(|e| {
                StellaError::Parse(format!("lbol flux parse '{tok}': {e}"))
            })?;
            pos += 8;
        }

        let l_max = nfrus.max(0).min(NFREQ as i32) as usize;
        let mut sum_bol = 0.0_f64;
        for l_idx in 1..=l_max {
            sum_bol += pow(10.0, ttt[l_idx - 1])
                * (state.freq[l_idx] - state.freq[l_idx - 1])
                * state.ufreq;
        }
        let mut sum_ubvri = 0.0_f64;
        for l_idx in lb..=lf {
            sum_ubvri += pow(10.0, ttt[l_idx - 1])
                * (state.freq[l_idx] - state.freq[l_idx - 1])
                * state.ufreq;
        }
        let mut sum_xeuv = 0.0_f64;
        for l_idx in (lf + 1)..=l_max {
            sum_xeuv += pow(10.0, ttt[l_idx - 1])
                * (state.freq[l_idx] - state.freq[l_idx - 1])
                * state.ufreq;
        }
        let mut sum_far_ir = 0.0_f64;
        for l_idx in 1..lb {
            sum_far_ir += pow(10.0, ttt[l_idx - 1])
                * (state.freq[l_idx] - state.freq[l_idx - 1])
                * state.ufreq;
        }

        // `write(51, '(F15.10,5F10.3)')` (`lbol.f:156`).
        out.push_str(&fmt_f(t_tt, 15, 10, 0));
        out.push_str(&fmt_f(log10(sum_ubvri), 10, 3, 0));
        out.push_str(&fmt_f(log10(sum_bol), 10, 3, 0));
        out.push_str(&fmt_f(log10(sum_xeuv), 10, 3, 0));
        out.push_str(&fmt_f(log10(sum_far_ir), 10, 3, 0));
        out.push('\n');
    }

    Ok(out.into_bytes())
}
