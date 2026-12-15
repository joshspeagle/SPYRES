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

#[derive(Clone)]
enum ListToken {
    Null,
    Bare(String),
    Quoted,
}

enum ListReadOutcome {
    Values(Vec<ListToken>, usize),
    FormatError,
    Eof,
}

/// Parse one formatted record for list-directed tokens (`/`, `k*val`, `k*`,
/// comma nulls). Returns `(tokens, slash_terminated)`.
fn parse_list_record(
    line: &str,
    sep_comma: &mut bool,
) -> Result<(Vec<ListToken>, bool), ()> {
    let bytes = line.as_bytes();
    let len = bytes.len();
    let mut i = 0_usize;
    let skip_ws = |idx: &mut usize| {
        while *idx < len && (bytes[*idx] == b' ' || bytes[*idx] == b'\t') {
            *idx += 1;
        }
    };
    skip_ws(&mut i);
    let mut toks = Vec::new();
    let mut slashed = false;
    while i < len {
        if bytes[i] == b'/' {
            slashed = true;
            break;
        }
        if bytes[i] == b',' {
            if *sep_comma {
                toks.push(ListToken::Null);
            }
            *sep_comma = true;
            i += 1;
            skip_ws(&mut i);
            continue;
        }
        if bytes[i] == b'\'' || bytes[i] == b'"' {
            let quote = bytes[i];
            i += 1;
            let mut closed = false;
            while i < len {
                if bytes[i] == quote {
                    if i + 1 < len && bytes[i + 1] == quote {
                        i += 2;
                    } else {
                        i += 1;
                        closed = true;
                        break;
                    }
                } else {
                    i += 1;
                }
            }
            if !closed {
                return Err(());
            }
            *sep_comma = false;
            toks.push(ListToken::Quoted);
        } else {
            let start = i;
            while i < len
                && bytes[i] != b' '
                && bytes[i] != b'\t'
                && bytes[i] != b','
                && bytes[i] != b'/'
            {
                i += 1;
            }
            let raw = &line[start..i];
            *sep_comma = false;
            if let Some((cnt_str, rest)) = raw.split_once('*') {
                let count = cnt_str.parse::<usize>().map_err(|_| ())?;
                if count == 0 {
                    return Err(());
                }
                let item = if rest.is_empty() {
                    ListToken::Null
                } else if rest.starts_with('\'') || rest.starts_with('"') {
                    ListToken::Quoted
                } else {
                    ListToken::Bare(rest.to_string())
                };
                for _ in 0..count {
                    toks.push(item.clone());
                }
            } else {
                toks.push(ListToken::Bare(raw.to_string()));
            }
        }
        skip_ws(&mut i);
        if i < len && bytes[i] == b',' {
            *sep_comma = true;
            i += 1;
            skip_ws(&mut i);
        }
    }
    Ok((toks, slashed))
}

/// Items of a list-directed read of `n` values from the lines starting at
/// `pos` (blank lines are skipped, a short line continues on the next, and `/`
/// terminates early leaving remaining slots `ListToken::Null`).
fn list_read(
    lines: &[FrqRecord],
    pos: usize,
    n: usize,
) -> Result<ListReadOutcome, AdiplsError> {
    let mut toks: Vec<ListToken> = Vec::with_capacity(n);
    let mut p = pos;
    let mut sep_comma = true;
    while toks.len() < n {
        let Some(rec) = lines.get(p) else {
            return Ok(ListReadOutcome::Eof);
        };
        let FrqRecord::Text(s) = rec else {
            return Err(AdiplsError::Solver {
                routine: "rdfrqr",
                message: "formatted read of an unformatted record".to_string(),
            });
        };
        p += 1;
        let trimmed = s.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok((rec_toks, slashed)) = parse_list_record(s, &mut sep_comma)
        else {
            return Ok(ListReadOutcome::FormatError);
        };
        for t in rec_toks {
            if toks.len() < n {
                toks.push(t);
            }
        }
        if slashed {
            while toks.len() < n {
                toks.push(ListToken::Null);
            }
            return Ok(ListReadOutcome::Values(toks, p));
        }
    }
    Ok(ListReadOutcome::Values(toks, p))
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
/// [`AdiplsError::Solver`] for `icase < 0` (unset array elements upstream),
/// when list-directed null/`/` values leave variables unset (`#169`), and for
/// an `icase` upstream stops on (`rdfrqr.d.f:199-202`).
pub fn rdfrqr(
    icase: i32,
    ids: i64,
    cs: &mut [f64],
    st: &mut RdfrqrState,
    stream: &mut FrqStream,
) -> Result<RdfrqrOutput, AdiplsError> {
    rdfrqr_with_prev(icase, ids, cs, st, stream, None)
}

/// Same as [`rdfrqr`], supplying any previously initialized `(el, nord, frq)`
/// values from caller state (e.g. `signew`'s `save`d variables) so null items
/// or early `/` preserve them for `icase = 3` (`rdfrqr.d.f:109`).
///
/// # Errors
///
/// Same as [`rdfrqr`].
pub fn rdfrqr_with_prev(
    icase: i32,
    ids: i64,
    cs: &mut [f64],
    st: &mut RdfrqrState,
    stream: &mut FrqStream,
    prev: Option<(f64, i64, f64)>,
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
                ListReadOutcome::Eof => return Ok(err1(out)),
                ListReadOutcome::FormatError => return Ok(err2(out)),
                ListReadOutcome::Values(hdr_tokens, p) => {
                    let raw_xl = match &hdr_tokens[0] {
                        ListToken::Bare(s) => s.as_str(),
                        ListToken::Quoted => return Ok(err2(out)),
                        ListToken::Null => {
                            return Err(AdiplsError::Solver {
                                routine: "rdfrqr",
                                message: "list-directed null or '/' leaves \
                                          local xlobsn unset (rdfrqr.d.f:98, \
                                          #169)"
                                    .to_string(),
                            });
                        }
                    };
                    let Some(xlobsn) = fortran_f64(raw_xl) else {
                        return Ok(err2(out));
                    };
                    if xlobsn < 0.0 {
                        match list_read(&stream.records, p, 1)? {
                            ListReadOutcome::Eof => return Ok(err1(out)),
                            ListReadOutcome::FormatError => {
                                return Ok(err2(out));
                            }
                            ListReadOutcome::Values(skip_tokens, p2) => {
                                let skip_raw = match &skip_tokens[0] {
                                    ListToken::Bare(s) => s.as_str(),
                                    ListToken::Quoted => return Ok(err2(out)),
                                    ListToken::Null => {
                                        return Err(AdiplsError::Solver {
                                            routine: "rdfrqr",
                                            message: "list-directed null or \
                                                      '/' leaves local xnnobs \
                                                      unset (rdfrqr.d.f:100, \
                                                      #169)"
                                                .to_string(),
                                        });
                                    }
                                };
                                if fortran_f64(skip_raw).is_none() {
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
            ListReadOutcome::Eof => return Ok(err1(out)),
            ListReadOutcome::FormatError => return Ok(err2(out)),
            ListReadOutcome::Values(row_tokens, p) => {
                let el = match &row_tokens[0] {
                    ListToken::Bare(tok) => {
                        let Some(v) = fortran_f64(tok) else {
                            return Ok(err2(out));
                        };
                        v
                    }
                    ListToken::Quoted => return Ok(err2(out)),
                    ListToken::Null => {
                        let Some((p_el, _, _)) = prev else {
                            return Err(AdiplsError::Solver {
                                routine: "rdfrqr",
                                message: "list-directed null or '/' leaves el \
                                          unset (rdfrqr.d.f:109, #169)"
                                    .to_string(),
                            });
                        };
                        p_el
                    }
                };
                let nord = match &row_tokens[1] {
                    ListToken::Bare(tok) => {
                        let Ok(v) = tok.parse::<i64>() else {
                            return Ok(err2(out));
                        };
                        v
                    }
                    ListToken::Quoted => return Ok(err2(out)),
                    ListToken::Null => {
                        let Some((_, p_nord, _)) = prev else {
                            return Err(AdiplsError::Solver {
                                routine: "rdfrqr",
                                message: "list-directed null or '/' leaves \
                                          nord unset (rdfrqr.d.f:109, #169)"
                                    .to_string(),
                            });
                        };
                        p_nord
                    }
                };
                let frq = match &row_tokens[2] {
                    ListToken::Bare(tok) => {
                        let Some(v) = fortran_f64(tok) else {
                            return Ok(err2(out));
                        };
                        v
                    }
                    ListToken::Quoted => return Ok(err2(out)),
                    ListToken::Null => {
                        let Some((_, _, p_frq)) = prev else {
                            return Err(AdiplsError::Solver {
                                routine: "rdfrqr",
                                message: "list-directed null or '/' leaves \
                                          frq unset (rdfrqr.d.f:109, #169)"
                                    .to_string(),
                            });
                        };
                        p_frq
                    }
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
