// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust port of MESA 26.4.1 ADIPLS `rdfrqr`, which reads one frequency
//! from a summary or observed-frequency file
//! (`adipls/adipack.c/adipls/rdfrqr.d.f`, `#171`, `#1301`).
//!
//! Upstream reads Fortran units. Here the file is a [`FrqStream`] of
//! in-memory records with the same sequential position. Unformatted
//! records are [`FrqRecord::Doubles`]; formatted lines (`icase = 3`) are
//! [`FrqRecord::Text`] and are read as list-directed input.
//!
//! The single-precision reads (`icase < 0`) leave array elements unset
//! upstream (`csd(6:7)` for `icase = -2` at `rdfrqr.d.f:73-79`, and
//! `csd(43:50)` for the 50-element reads at `rdfrqr.d.f:131-142`), so those
//! paths return an explicit error. The diagnostic frequency check
//! (`frq1`, `icerr`, `cgrav`, `twopi`; `rdfrqr.d.f:161-167`) only feeds
//! `write` statements and is not reproduced. `rdobsf`
//! (`rdfrqr.d.f:227-296`) is declared not applicable because nothing in
//! the linked library calls it.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use spyres_math::f_sqrt_mesa;

use crate::error::AdiplsError;

/// One record of a frequency file.
#[derive(Debug, Clone, PartialEq)]
pub enum FrqRecord {
    /// An unformatted record of double-precision values.
    Doubles(Vec<f64>),
    /// A formatted line.
    Text(String),
}

/// Sequential file of [`FrqRecord`]s with a read position.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FrqStream {
    /// The records in file order.
    pub records: Vec<FrqRecord>,
    /// Index of the next record to read.
    pub pos: usize,
}

/// Values `rdfrqr` keeps between calls (`data initrd, idsp /0, -1/`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RdfrqrState {
    /// Set once the header of a formatted file has been read (`initrd`).
    pub initrd: i32,
    /// Unit of the last formatted file (`idsp`).
    pub idsp: i64,
}

impl Default for RdfrqrState {
    fn default() -> Self {
        Self {
            initrd: 0,
            idsp: -1,
        }
    }
}

/// Results of [`rdfrqr`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RdfrqrOutput {
    /// Degree (`el`).
    pub el: f64,
    /// Radial order (`nord`).
    pub nord: i64,
    /// Squared dimensionless frequency (`sig`).
    pub sig: f64,
    /// Frequency in microHz (`frq`).
    pub frq: f64,
    /// Kinetic energy (`ekin`).
    pub ekin: f64,
    /// Zero, one at end of file, two on a read error (`ierr`).
    pub ierr: i32,
}

fn fortran_f64(tok: &str) -> Option<f64> {
    let t = tok.replace(['d', 'D'], "e");
    t.parse::<f64>().ok()
}

/// Items of a list-directed read of `n` values from the lines starting at
/// `pos` (blank lines are skipped, a short line continues on the next).
/// Returns the tokens and the new position, or `None` at end of file.
fn list_read(
    lines: &[FrqRecord],
    pos: usize,
    n: usize,
) -> Result<Option<(Vec<String>, usize)>, AdiplsError> {
    let mut toks: Vec<String> = Vec::new();
    let mut p = pos;
    while toks.len() < n {
        let Some(rec) = lines.get(p) else {
            return Ok(None);
        };
        let FrqRecord::Text(s) = rec else {
            return Err(AdiplsError::Solver {
                routine: "rdfrqr",
                message: "formatted read of an unformatted record".to_string(),
            });
        };
        p += 1;
        if s.contains('/') || s.contains('*') || s.contains(",,") {
            return Err(AdiplsError::Solver {
                routine: "rdfrqr",
                message: "list-directed null values, slashes and repeat counts are not supported"
                    .to_string(),
            });
        }
        for t in s.split(|c: char| c == ',' || c.is_whitespace()) {
            if !t.is_empty() && toks.len() < n {
                toks.push(t.to_string());
            }
        }
    }
    Ok(Some((toks, p)))
}

/// Read one frequency (`rdfrqr`,
/// `adipls/adipack.c/adipls/rdfrqr.d.f:1-226`).
///
/// `cs` receives the summary (`cs(1:7)` for `icase = 2`, `cs(1:50)` for
/// `icase` 1, 4 and 5). `icase = 3` reads `el, nord, frq` from a formatted
/// line.
///
/// # Errors
///
/// [`AdiplsError::Solver`] for `icase < 0` (unset array elements upstream)
/// and for an `icase` upstream stops on (`rdfrqr.d.f:199-202`).
pub fn rdfrqr(
    icase: i32,
    ids: i64,
    cs: &mut [f64],
    st: &mut RdfrqrState,
    stream: &mut FrqStream,
) -> Result<RdfrqrOutput, AdiplsError> {
    let icasea = icase.abs();
    let mut out = RdfrqrOutput {
        el: 0.0,
        nord: 0,
        sig: 0.0,
        frq: 0.0,
        ekin: 0.0,
        ierr: 0,
    };
    // Deferred #1368: the single-precision reads leave csd elements unset.
    if icase < 0 {
        return Err(AdiplsError::Solver {
            routine: "rdfrqr",
            message: "single-precision summary reads leave csd elements unset \
                      (rdfrqr.d.f:73-79, rdfrqr.d.f:131-142, deferred #1368)"
                .to_string(),
        });
    }
    let err1 = |mut o: RdfrqrOutput| {
        o.ierr = 1;
        o
    };
    let err2 = |mut o: RdfrqrOutput| {
        o.ierr = 2;
        o
    };
    if icasea == 2 {
        // rdfrqr.d.f:63-88
        let Some(rec) = stream.records.get(stream.pos) else {
            return Ok(err1(out));
        };
        stream.pos += 1;
        let FrqRecord::Doubles(v) = rec else {
            return Ok(err2(out));
        };
        if v.len() < 7 {
            return Ok(err2(out));
        }
        cs[..7].copy_from_slice(&v[..7]);
        out.el = cs[0];
        out.nord = cs[1].round() as i64;
        out.sig = cs[2];
        out.frq = 1000.0 * cs[4];
        out.ekin = cs[3];
        return Ok(out);
    }
    if icasea == 3 {
        // rdfrqr.d.f:96-113
        if st.initrd == 0 || ids != st.idsp {
            // skpcom (skpcom.f:1-28): skip lines starting with '#'
            while let Some(FrqRecord::Text(s)) = stream.records.get(stream.pos)
            {
                if s.starts_with('#') {
                    stream.pos += 1;
                } else {
                    break;
                }
            }
            match list_read(&stream.records, stream.pos, 1)? {
                None => return Ok(err1(out)),
                Some((toks, p)) => {
                    let Some(xlobsn) = fortran_f64(&toks[0]) else {
                        return Ok(err2(out));
                    };
                    if xlobsn < 0.0 {
                        match list_read(&stream.records, p, 1)? {
                            None => return Ok(err1(out)),
                            Some((t2, p2)) => {
                                if fortran_f64(&t2[0]).is_none() {
                                    return Ok(err2(out));
                                }
                                stream.pos = p2;
                            }
                        }
                    }
                    // otherwise `backspace ids`: the line is read again
                }
            }
            st.idsp = ids;
            st.initrd = 1;
        }
        match list_read(&stream.records, stream.pos, 3)? {
            None => return Ok(err1(out)),
            Some((toks, p)) => {
                let (Some(el), Ok(nord), Some(frq)) = (
                    fortran_f64(&toks[0]),
                    toks[1].parse::<i64>(),
                    fortran_f64(&toks[2]),
                ) else {
                    return Ok(err2(out));
                };
                stream.pos = p;
                out.el = el;
                out.nord = nord;
                out.frq = frq;
                out.sig = 0.0;
                out.ekin = 0.0;
            }
        }
        return Ok(out);
    }
    if !(icasea == 1 || icasea == 4 || icasea == 5) {
        return Err(AdiplsError::Solver {
            routine: "rdfrqr",
            message: format!("icase = {icase} is illegal (rdfrqr.d.f:199-202)"),
        });
    }
    // rdfrqr.d.f:121-126: skip x-records, which have cs(2) <= 1
    loop {
        let Some(rec) = stream.records.get(stream.pos) else {
            return Ok(err1(out));
        };
        stream.pos += 1;
        let FrqRecord::Doubles(v) = rec else {
            return Ok(err2(out));
        };
        if v.len() < 50 {
            return Ok(err2(out));
        }
        cs[..50].copy_from_slice(&v[..50]);
        if cs[1] > 1.0 {
            break;
        }
    }
    out.el = cs[17];
    out.nord = cs[18].round() as i64;
    out.ekin = cs[23];
    match icasea {
        1 => {
            out.sig = cs[20];
            if out.sig <= 0.0 {
                out.sig = cs[19];
            }
            out.frq = 1000.0 * cs[26];
            if out.frq <= 0.0 {
                out.frq = f_sqrt_mesa(out.sig / cs[19]) * 16_666.666_666_7_f64
                    / cs[24];
            }
        }
        4 => {
            out.sig = cs[19];
            out.frq = 16_666.666_666_7_f64 / cs[24];
        }
        _ => {
            out.sig = cs[20];
            if out.sig <= 0.0 {
                out.sig = cs[19];
            }
            if cs[36] != 0.0 {
                out.frq = 1000.0 * cs[36];
            } else if cs[26] > 0.0 {
                out.frq = 1000.0 * cs[26];
            } else {
                out.frq = 16_666.666_667_f64 / cs[24];
            }
        }
    }
    Ok(out)
}
