//! Unwired sparse-chunk, quad-precision CSC, and Harwell-Boeing I/O routines
//! (`mtx`).
//!
//! Matches the 6 remaining previously unmapped routines across
//! `mtx/private/mtx_support.f90`, `mtx/public/mtx_formats.dek`, and
//! `mtx/public/mtx_lib.f90`:
//! - [`do_chunk_band_to_row_sparse`] (`mtx/private/mtx_support.f90:252-299`)
//! - [`do_dense_to_col_sparse_0_based_qp`]
//!   (`mtx/private/mtx_support.f90:521-554`)
//! - [`read_hbcode1`] (`mtx/private/mtx_support.f90:855-896`)
//! - [`write_hbcode1`] (`mtx/private/mtx_support.f90:899-1015`)
//! - [`dense_to_col_with_diag_0_based_qp`]
//!   (`mtx/public/mtx_formats.dek:174-185`)
//! - [`mtx_write_hbcode1`] (`mtx/public/mtx_lib.f90:200-208`)

use crate::MtxError;
use spyres_math::Quad;
use std::fmt::Write as _;

/// Harwell-Boeing `RUA` sparse matrix payload parsed by [`read_hbcode1`]
/// (`mtx/private/mtx_support.f90:855-896`).
#[derive(Debug, Clone, PartialEq)]
pub struct HarwellBoeingMatrix {
    /// 72-character title header field (trimmed on parse).
    pub title: String,
    /// 8-character matrix key identifier (trimmed on parse).
    pub key: String,
    /// 3-character Harwell-Boeing matrix type code (e.g., `"RUA"`).
    pub mxtype: String,
    /// Number of matrix rows (`NROW`).
    pub nrow: usize,
    /// Number of matrix columns (`NCOL`).
    pub ncol: usize,
    /// Number of stored structural/numerical entries (`NNZERO`).
    pub nnzero: usize,
    /// 1-based compressed-column pointer array of length `ncol + 1`.
    pub colptr: Vec<usize>,
    /// 1-based row index array of length `nnzero`.
    pub rowind: Vec<usize>,
    /// Matrix values of length `nnzero` when `valcrd > 0`, or empty otherwise.
    pub values: Vec<f64>,
}

/// Converts one row-range chunk `[i_lo[chunk], i_hi[chunk]]` (1-based) from
/// row-major band storage `ab` of shape `(ldab, n)` into 1-based CSR buffers
/// `(rowptr, colind, values)`, matching `do_chunk_band_to_row_sparse`
/// (`mtx/private/mtx_support.f90:252-299`).
///
/// Updates `nz_per_chunk[chunk]` on success.
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] if chunk indices or band offsets are
/// invalid, [`MtxError::DimensionMismatch`] if any slice is smaller than the
/// declared dimensions, or [`MtxError::CapacityExceeded`] with the 1-based
/// row index if `nz > nz_max[chunk]`.
pub fn do_chunk_band_to_row_sparse(
    chunk: usize,
    ldab: usize,
    n: usize,
    nzmax: usize,
    nz_per_chunk: &mut [usize],
    nz_start: &[usize],
    nz_max: &[usize],
    ml: usize,
    mu: usize,
    idiag: usize,
    diags: bool,
    i_lo: &[usize],
    i_hi: &[usize],
    ab: &[f64],
    rowptr: &mut [usize],
    colind: &mut [usize],
    values: &mut [f64],
) -> Result<(), MtxError> {
    if chunk >= nz_per_chunk.len()
        || chunk >= nz_start.len()
        || chunk >= nz_max.len()
        || chunk >= i_lo.len()
        || chunk >= i_hi.len()
    {
        return Err(MtxError::InvalidParameter(
            "chunk index out of bounds for chunk metadata slices",
        ));
    }
    if n == 0 || ab.len() < ldab * n || rowptr.len() < n + 1 {
        return Err(MtxError::DimensionMismatch(
            "ab or rowptr buffer too small for do_chunk_band_to_row_sparse",
        ));
    }
    if colind.len() < nzmax || values.len() < nzmax {
        return Err(MtxError::DimensionMismatch(
            "colind or values buffer smaller than nzmax",
        ));
    }
    if nz_start[chunk] == 0 {
        return Err(MtxError::InvalidParameter(
            "1-based nz_start must be >= 1",
        ));
    }
    let row_lo = i_lo[chunk];
    let row_hi = i_hi[chunk];
    if row_lo == 0 || row_hi > n {
        return Err(MtxError::InvalidParameter(
            "chunk row bounds out of 1..=n range",
        ));
    }

    let mut nz = nz_start[chunk] - 1;
    for i in row_lo..=row_hi {
        rowptr[i - 1] = nz + 1;
        let j_min = i.saturating_sub(ml).max(1);
        let j_max = (i + mu).min(n);
        for j in j_min..=j_max {
            let ab_row_1based = (idiag + i).checked_sub(j).ok_or(
                MtxError::InvalidParameter("band row index underflow"),
            )?;
            if ab_row_1based == 0 || ab_row_1based > ldab {
                return Err(MtxError::InvalidParameter(
                    "band row index exceeds ldab",
                ));
            }
            let val = ab[(ab_row_1based - 1) * n + (j - 1)];
            if val == 0.0 && (i != j || !diags) {
                continue;
            }
            nz += 1;
            if nz > nz_max[chunk] {
                return Err(MtxError::CapacityExceeded(i));
            }
            if nz > nzmax {
                return Err(MtxError::DimensionMismatch(
                    "chunk entry count exceeds nzmax (#169)",
                ));
            }
            values[nz - 1] = val;
            colind[nz - 1] = j;
        }
    }
    nz_per_chunk[chunk] = nz + 1 - nz_start[chunk];
    Ok(())
}

/// Converts `f64` to IEEE `binary128` matching `libgcc`'s `__extenddftf2`
/// (`mtx_support.o:0x4447`), preserving NaN sign bit and 52-bit payload.
fn f64_to_quad_mesa(val: f64) -> Quad {
    if val.is_nan() {
        let bits = val.to_bits();
        let sign = u128::from(bits >> 63) << 127;
        let exp = 0x7FFF_u128 << 112;
        let qnan = 1_u128 << 111;
        let payload = u128::from(bits & ((1_u64 << 52) - 1)) << (112 - 52);
        Quad::from_bits(sign | exp | qnan | payload)
    } else {
        Quad::from_f64(val)
    }
}

/// Converts a row-major `n x ndim` matrix `a` (`a[i * ndim + j]`) into 0-based
/// compressed-column sparse storage with IEEE-754 `binary128` (`Quad`) values,
/// matching `do_dense_to_col_sparse_0_based_qp`
/// (`mtx/private/mtx_support.f90:521-554`).
///
/// Returns the populated non-zero entry count `nz`.
///
/// # Errors
///
/// Returns [`MtxError::InvalidParameter`] if `ndim < n`,
/// [`MtxError::DimensionMismatch`] if any buffer is smaller than required, or
/// [`MtxError::CapacityExceeded`] with the 1-based column index if `nz > nzmax`.
pub fn do_dense_to_col_sparse_0_based_qp(
    n: usize,
    ndim: usize,
    a: &[f64],
    nzmax: usize,
    colptr: &mut [usize],
    rowind: &mut [usize],
    values: &mut [Quad],
    diags: bool,
) -> Result<usize, MtxError> {
    if ndim < n {
        return Err(MtxError::InvalidParameter("ndim must be >= n"));
    }
    if a.len() < n * ndim
        || colptr.len() < n + 1
        || rowind.len() < nzmax
        || values.len() < nzmax
    {
        return Err(MtxError::DimensionMismatch(
            "buffer too small for do_dense_to_col_sparse_0_based_qp",
        ));
    }
    let mut nz = 0_usize;
    for j in 0..n {
        colptr[j] = nz;
        for i in 0..n {
            let val = a[i * ndim + j];
            if val == 0.0 && (i != j || !diags) {
                continue;
            }
            if nz >= nzmax {
                return Err(MtxError::CapacityExceeded(j + 1));
            }
            values[nz] = f64_to_quad_mesa(val);
            rowind[nz] = i;
            nz += 1;
        }
    }
    colptr[n] = nz;
    Ok(nz)
}

/// Converts a row-major `n x ndim` dense matrix into 0-based CSC storage with
/// explicit diagonal retention in IEEE-754 `binary128` (`Quad`) precision,
/// matching `dense_to_col_with_diag_0_based_qp`
/// (`mtx/public/mtx_formats.dek:174-185`).
///
/// # Errors
///
/// Propagates errors from [`do_dense_to_col_sparse_0_based_qp`].
pub fn dense_to_col_with_diag_0_based_qp(
    n: usize,
    ndim: usize,
    a: &[f64],
    nzmax: usize,
    colptr: &mut [usize],
    rowind: &mut [usize],
    values: &mut [Quad],
) -> Result<usize, MtxError> {
    do_dense_to_col_sparse_0_based_qp(
        n, ndim, a, nzmax, colptr, rowind, values, true,
    )
}

fn parse_hb_float_token(tok: &str) -> Result<f64, MtxError> {
    let trimmed = tok.trim();
    if trimmed.is_empty() {
        return Err(MtxError::ParseError("empty HB floating-point field"));
    }
    let normalized = trimmed.replace(['D', 'd'], "E");
    if let Ok(v) = normalized.parse::<f64>() {
        return Ok(v);
    }
    // Fortran E/1pE formats omit 'E' when |exponent| >= 100 (e.g. `1.2345-105`).
    let bytes = normalized.as_bytes();
    for idx in 1..bytes.len() {
        if (bytes[idx] == b'+' || bytes[idx] == b'-')
            && bytes[idx - 1] != b'E'
            && bytes[idx - 1] != b'e'
        {
            let mut with_exp = String::with_capacity(normalized.len() + 1);
            with_exp.push_str(&normalized[..idx]);
            with_exp.push('E');
            with_exp.push_str(&normalized[idx..]);
            return with_exp.parse::<f64>().map_err(|_| {
                MtxError::ParseError("invalid HB floating-point token")
            });
        }
    }
    Err(MtxError::ParseError("invalid HB floating-point token"))
}

fn split_hb_paren_groups(hdr4: &str) -> Result<Vec<&str>, MtxError> {
    let mut groups = Vec::new();
    let mut depth = 0_usize;
    let mut start = None;
    for (idx, ch) in hdr4.char_indices() {
        match ch {
            '(' => {
                if depth == 0 {
                    start = Some(idx + 1);
                }
                depth += 1;
            }
            ')' => {
                if depth == 0 {
                    return Err(MtxError::ParseError(
                        "unmatched ')' in HB format header",
                    ));
                }
                depth -= 1;
                if depth == 0 {
                    let s = start.ok_or(MtxError::ParseError(
                        "malformed HB format group",
                    ))?;
                    groups.push(&hdr4[s..idx]);
                    start = None;
                }
            }
            _ => {}
        }
    }
    if depth != 0 {
        return Err(MtxError::ParseError("unclosed '(' in HB format header"));
    }
    Ok(groups)
}

fn strip_fortran_scale_prefix(s: &str) -> &str {
    let t = s.trim();
    let after_sign = t.strip_prefix(['+', '-']).unwrap_or(t);
    let digits_len = after_sign.bytes().take_while(u8::is_ascii_digit).count();
    if digits_len > 0
        && after_sign
            .as_bytes()
            .get(digits_len)
            .is_some_and(|&b| b == b'p' || b == b'P')
    {
        after_sign[digits_len + 1..].trim()
    } else {
        t
    }
}

fn parse_hb_repeat_width(
    spec: &str,
    letters: &[char],
    err_label: &'static str,
) -> Result<(usize, usize), MtxError> {
    let clean = strip_fortran_scale_prefix(spec);
    let (outer_rep, body) = if let Some(open) = clean.find('(') {
        let inner = clean
            .strip_suffix(')')
            .ok_or(MtxError::ParseError(err_label))?;
        let rep_part = clean[..open].trim();
        let outer = if rep_part.is_empty() {
            1_usize
        } else {
            rep_part
                .parse::<usize>()
                .map_err(|_| MtxError::ParseError(err_label))?
        };
        (outer, strip_fortran_scale_prefix(&inner[open + 1..]))
    } else {
        (1_usize, clean)
    };
    let kind_idx = body.find(letters).ok_or(MtxError::ParseError(err_label))?;
    let rep_str = body[..kind_idx].trim();
    let inner_rep = if rep_str.is_empty() {
        1_usize
    } else {
        rep_str
            .parse::<usize>()
            .map_err(|_| MtxError::ParseError(err_label))?
    };
    let per_line = outer_rep
        .checked_mul(inner_rep)
        .ok_or(MtxError::ParseError(err_label))?;
    let width_str = body[kind_idx + 1..]
        .split('.')
        .next()
        .ok_or(MtxError::ParseError(err_label))?
        .trim();
    let width: usize = width_str
        .parse()
        .map_err(|_| MtxError::ParseError(err_label))?;
    if per_line == 0 || width == 0 {
        return Err(MtxError::ParseError(err_label));
    }
    Ok((per_line, width))
}

fn read_fixed_fields<'a, T, F>(
    lines: &mut impl Iterator<Item = &'a str>,
    count: usize,
    per_line: usize,
    width: usize,
    eof_err: &'static str,
    parse_err: &'static str,
    mut parse_field: F,
) -> Result<Vec<T>, MtxError>
where
    F: FnMut(&str) -> Result<T, MtxError>,
{
    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        let row_str = lines.next().ok_or(MtxError::ParseError(eof_err))?;
        if !row_str.is_ascii() {
            return Err(MtxError::ParseError(parse_err));
        }
        let take = per_line.min(count - out.len());
        let max_end = take * width;
        if row_str.len() > max_end && !row_str[max_end..].trim().is_empty() {
            return Err(MtxError::ParseError(parse_err));
        }
        for slot in 0..take {
            let start = slot * width;
            if start >= row_str.len() {
                return Err(MtxError::ParseError(parse_err));
            }
            let end = ((slot + 1) * width).min(row_str.len());
            out.push(parse_field(&row_str[start..end])?);
        }
    }
    Ok(out)
}

/// Parses a Harwell-Boeing compressed-column sparse matrix from ASCII text,
/// matching `read_hbcode1` (`mtx/private/mtx_support.f90:855-896`).
///
/// # Errors
///
/// Returns [`MtxError::ParseError`] if any header record, pointer array,
/// row index array, or value block is truncated or malformed.
pub fn read_hbcode1(text: &str) -> Result<HarwellBoeingMatrix, MtxError> {
    let mut lines = text.lines();
    let hdr1 = lines
        .next()
        .ok_or(MtxError::ParseError("missing HB title line"))?;
    let hdr2 = lines
        .next()
        .ok_or(MtxError::ParseError("missing HB card count line"))?;
    let hdr3 = lines
        .next()
        .ok_or(MtxError::ParseError("missing HB dimension line"))?;
    let hdr4 = lines
        .next()
        .ok_or(MtxError::ParseError("missing HB format line"))?;

    let (title, key) = if hdr1.len() >= 72 {
        (hdr1[..72].trim().to_string(), hdr1[72..].trim().to_string())
    } else {
        (hdr1.trim().to_string(), String::new())
    };

    let mut counts = hdr2.split_whitespace();
    let _totcrd: usize = counts
        .next()
        .ok_or(MtxError::ParseError("missing TOTCRD"))?
        .parse()
        .map_err(|_| MtxError::ParseError("invalid TOTCRD"))?;
    let _ptrcrd: usize = counts
        .next()
        .ok_or(MtxError::ParseError("missing PTRCRD"))?
        .parse()
        .map_err(|_| MtxError::ParseError("invalid PTRCRD"))?;
    let _indcrd: usize = counts
        .next()
        .ok_or(MtxError::ParseError("missing INDCRD"))?
        .parse()
        .map_err(|_| MtxError::ParseError("invalid INDCRD"))?;
    let valcrd: usize = counts
        .next()
        .ok_or(MtxError::ParseError("missing VALCRD"))?
        .parse()
        .map_err(|_| MtxError::ParseError("invalid VALCRD"))?;

    let mut hdr3_toks = hdr3.split_whitespace();
    let mxtype = hdr3_toks
        .next()
        .ok_or(MtxError::ParseError("missing MXTYPE"))?
        .to_string();
    let nrow: usize = hdr3_toks
        .next()
        .ok_or(MtxError::ParseError("missing NROW"))?
        .parse()
        .map_err(|_| MtxError::ParseError("invalid NROW"))?;
    let ncol: usize = hdr3_toks
        .next()
        .ok_or(MtxError::ParseError("missing NCOL"))?
        .parse()
        .map_err(|_| MtxError::ParseError("invalid NCOL"))?;
    let nnzero: usize = hdr3_toks
        .next()
        .ok_or(MtxError::ParseError("missing NNZERO"))?
        .parse()
        .map_err(|_| MtxError::ParseError("invalid NNZERO"))?;

    let fmt_groups = split_hb_paren_groups(hdr4)?;
    let ptr_spec = fmt_groups
        .first()
        .ok_or(MtxError::ParseError("missing HB PTRFMT"))?;
    let ind_spec = fmt_groups
        .get(1)
        .ok_or(MtxError::ParseError("missing HB INDFMT"))?;
    let (ptr_per, ptr_w) =
        parse_hb_repeat_width(ptr_spec, &['I', 'i'], "invalid HB PTRFMT")?;
    let (ind_per, ind_w) =
        parse_hb_repeat_width(ind_spec, &['I', 'i'], "invalid HB INDFMT")?;

    let colptr = read_fixed_fields(
        &mut lines,
        ncol + 1,
        ptr_per,
        ptr_w,
        "unexpected EOF in HB colptr",
        "invalid HB colptr",
        |field| {
            let trimmed = field.trim();
            if trimmed.is_empty() {
                return Err(MtxError::ParseError("invalid HB colptr"));
            }
            trimmed
                .parse::<usize>()
                .map_err(|_| MtxError::ParseError("invalid HB colptr"))
        },
    )?;
    let rowind = read_fixed_fields(
        &mut lines,
        nnzero,
        ind_per,
        ind_w,
        "unexpected EOF in HB rowind",
        "invalid HB rowind",
        |field| {
            let trimmed = field.trim();
            if trimmed.is_empty() {
                return Err(MtxError::ParseError("invalid HB rowind"));
            }
            trimmed
                .parse::<usize>()
                .map_err(|_| MtxError::ParseError("invalid HB rowind"))
        },
    )?;

    let values = if valcrd > 0 {
        let val_spec = fmt_groups
            .get(2)
            .ok_or(MtxError::ParseError("missing HB VALFMT"))?;
        let (val_per, val_w) = parse_hb_repeat_width(
            val_spec,
            &['E', 'e', 'D', 'd', 'F', 'f', 'G', 'g'],
            "invalid HB VALFMT",
        )?;
        read_fixed_fields(
            &mut lines,
            nnzero,
            val_per,
            val_w,
            "unexpected EOF in HB values",
            "invalid HB value field",
            parse_hb_float_token,
        )?
    } else {
        Vec::new()
    };

    Ok(HarwellBoeingMatrix {
        title,
        key,
        mxtype,
        nrow,
        ncol,
        nnzero,
        colptr,
        rowind,
        values,
    })
}

fn format_fortran_1pe27_16(v: f64) -> String {
    if v.is_nan() {
        return format!("{:>27}", "NaN");
    }
    if v == f64::INFINITY {
        return format!("{:>27}", "Infinity");
    }
    if v == f64::NEG_INFINITY {
        return format!("{:>27}", "-Infinity");
    }
    let formatted = format!("{v:.16e}");
    let Some((mant, exp_str)) = formatted.split_once('e') else {
        return format!("{formatted:>27}");
    };
    let Ok(exp) = exp_str.parse::<i32>() else {
        return format!("{formatted:>27}");
    };
    let exp_suffix = if exp.abs() < 100 {
        format!("E{exp:+03}")
    } else {
        format!("{exp:+04}")
    };
    let body = format!("{mant}{exp_suffix}");
    format!("{body:>27}")
}

/// Formats a general sparse matrix in Harwell-Boeing `RUA` text format,
/// matching `write_hbcode1` (`mtx/private/mtx_support.f90:899-1015`).
///
/// # Errors
///
/// Returns [`MtxError::DimensionMismatch`] if `colptr.len() < ncol + 1`,
/// `rowind.len() < nnzero`, or `values.len() < nnzero`.
pub fn write_hbcode1(
    nrow: usize,
    ncol: usize,
    nnzero: usize,
    values: &[f64],
    rowind: &[usize],
    colptr: &[usize],
) -> Result<String, MtxError> {
    if colptr.len() < ncol + 1 || rowind.len() < nnzero || values.len() < nnzero
    {
        return Err(MtxError::DimensionMismatch(
            "colptr, rowind, or values too small for write_hbcode1",
        ));
    }
    let ptrcrd = (ncol + 1) / 10 + 1;
    let indcrd = nnzero / 12 + 1;
    let valcrd = nnzero / 5 + 1;
    let rhscrd = 0_usize;
    let totcrd = 3 + ptrcrd + indcrd + valcrd + rhscrd;
    let neltvl = 0_usize;

    let mut out = String::new();
    let _ = writeln!(out, "{:72}{:8}", "", "");
    let _ = writeln!(
        out,
        "{totcrd:14}{ptrcrd:14}{indcrd:14}{valcrd:14}{rhscrd:14}"
    );
    let _ = writeln!(
        out,
        "{:<3}{:11}{nrow:14}{ncol:14}{nnzero:14}{neltvl:14}",
        "RUA", ""
    );
    let _ = writeln!(
        out,
        "{:<16}{:<16}{:<20}{:<20}",
        "(10I8)", "(12I6)", "(5E27.16)", ""
    );

    for chunk in colptr[..=ncol].chunks(10) {
        for &c in chunk {
            let _ = write!(out, "{c:8}");
        }
        let _ = writeln!(out);
    }
    if nnzero == 0 {
        let _ = writeln!(out);
    } else {
        for chunk in rowind[..nnzero].chunks(12) {
            for &r in chunk {
                let _ = write!(out, "{r:6}");
            }
            let _ = writeln!(out);
        }
    }
    if valcrd > 0 {
        if nnzero == 0 {
            let _ = writeln!(out);
        } else {
            for chunk in values[..nnzero].chunks(5) {
                for &v in chunk {
                    out.push_str(&format_fortran_1pe27_16(v));
                }
                let _ = writeln!(out);
            }
        }
    }
    Ok(out)
}

/// Formats an `n x n` square compressed-column sparse matrix in Harwell-Boeing
/// `RUA` format, matching `mtx_write_hbcode1` (`mtx/public/mtx_lib.f90:200-208`).
///
/// # Errors
///
/// Propagates [`MtxError::DimensionMismatch`] from [`write_hbcode1`].
pub fn mtx_write_hbcode1(
    n: usize,
    nnzero: usize,
    values: &[f64],
    rowind: &[usize],
    colptr: &[usize],
) -> Result<String, MtxError> {
    write_hbcode1(n, n, nnzero, values, rowind, colptr)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sparse_band::band_to_row_sparse;

    #[test]
    fn chunk_band_to_row_sparse_matches_band_to_row_sparse() {
        let n = 4;
        let ml = 1;
        let mu = 1;
        let ldab = 3;
        let ab = [
            0.0, 2.0, 5.0, 8.0, // upper diag
            1.0, 4.0, 7.0, 10.0, // main diag
            3.0, 6.0, 9.0, 0.0, // sub diag
        ];
        let mut ref_rowptr = [0; 5];
        let mut ref_colind = [0; 12];
        let mut ref_vals = [0.0; 12];
        let ref_nz = band_to_row_sparse(
            n,
            ml,
            mu,
            &ab,
            ldab,
            12,
            &mut ref_rowptr,
            &mut ref_colind,
            &mut ref_vals,
        )
        .expect("ref band_to_row_sparse");

        let mut nz_per = [0; 2];
        let nz_start = [1, 7];
        let nz_max = [6, 12];
        let i_lo = [1, 3];
        let i_hi = [2, 4];
        let mut rowptr = [0; 5];
        let mut colind = [0; 12];
        let mut vals = [0.0; 12];
        let idiag = ldab - ml;
        do_chunk_band_to_row_sparse(
            0,
            ldab,
            n,
            12,
            &mut nz_per,
            &nz_start,
            &nz_max,
            ml,
            mu,
            idiag,
            false,
            &i_lo,
            &i_hi,
            &ab,
            &mut rowptr,
            &mut colind,
            &mut vals,
        )
        .expect("chunk 0");
        do_chunk_band_to_row_sparse(
            1,
            ldab,
            n,
            12,
            &mut nz_per,
            &nz_start,
            &nz_max,
            ml,
            mu,
            idiag,
            false,
            &i_lo,
            &i_hi,
            &ab,
            &mut rowptr,
            &mut colind,
            &mut vals,
        )
        .expect("chunk 1");

        assert_eq!(nz_per[0] + nz_per[1], ref_nz);
        assert_eq!(&vals[..nz_per[0]], &ref_vals[..nz_per[0]]);
        assert_eq!(&colind[..nz_per[0]], &ref_colind[..nz_per[0]]);
        assert_eq!(
            &vals[nz_start[1] - 1..nz_start[1] - 1 + nz_per[1]],
            &ref_vals[nz_per[0]..ref_nz]
        );
    }

    #[test]
    fn dense_to_col_sparse_0_based_qp_roundtrip_bits() {
        let a = [0.0, 2.5, 3.0, 0.0];
        let mut colptr = [0; 3];
        let mut rowind = [0; 4];
        let mut vals = [Quad::ZERO; 4];
        let nz = dense_to_col_with_diag_0_based_qp(
            2,
            2,
            &a,
            4,
            &mut colptr,
            &mut rowind,
            &mut vals,
        )
        .expect("dense_to_col_qp");
        assert_eq!(nz, 4);
        assert_eq!(colptr, [0, 2, 4]);
        assert_eq!(rowind, [0, 1, 0, 1]);
        assert_eq!(vals[0].to_bits(), Quad::from_f64(0.0).to_bits());
        assert_eq!(vals[1].to_bits(), Quad::from_f64(3.0).to_bits());
        assert_eq!(vals[2].to_bits(), Quad::from_f64(2.5).to_bits());
    }

    #[test]
    fn chunk_band_allows_nz_max_above_nzmax_and_qp_allows_n0() {
        // Guard removal 1: nz_max[chunk] > nzmax is allowed when actual chunk nnz <= nzmax
        let mut nz_per = [0; 1];
        let mut rowptr = [0; 3];
        let mut colind = [0; 2];
        let mut vals = [0.0; 2];
        let ab = [0.0, 2.0, 1.0, 0.0];
        do_chunk_band_to_row_sparse(
            0,
            2,
            2,
            2,
            &mut nz_per,
            &[1],
            &[10],
            0,
            0,
            1,
            true,
            &[1],
            &[2],
            &ab,
            &mut rowptr,
            &mut colind,
            &mut vals,
        )
        .expect("chunk > nzmax allowed when entries fit");
        assert_eq!(nz_per[0], 2);

        // Guard removal 3: n == 0 succeeds in _qp matching mtx_support.f90:537
        let mut colptr = [99_usize; 1];
        let mut rowind = [];
        let mut qvals = [];
        let nz = do_dense_to_col_sparse_0_based_qp(
            0,
            0,
            &[],
            0,
            &mut colptr,
            &mut rowind,
            &mut qvals,
            true,
        )
        .expect("n=0 qp");
        assert_eq!(nz, 0);
        assert_eq!(colptr[0], 0);
    }

    #[test]
    fn hbcode1_roundtrip_smoke() {
        let colptr = [1, 3, 4];
        let rowind = [1, 2, 2];
        let values = [2.0, -1.0, 1.234_567_890_123_456_7e-105];
        let text =
            mtx_write_hbcode1(2, 3, &values, &rowind, &colptr).expect("write");
        assert!(text.contains("     2.0000000000000000E+00"));
        assert!(text.contains("    -1.0000000000000000E+00"));
        assert!(text.contains("     1.2345678901234567-105"));
        let parsed = read_hbcode1(&text).expect("read");
        assert_eq!(parsed.nrow, 2);
        assert_eq!(parsed.ncol, 2);
        assert_eq!(parsed.nnzero, 3);
        assert_eq!(parsed.colptr, colptr);
        assert_eq!(parsed.rowind, rowind);
        for (a, b) in parsed.values.iter().zip(values.iter()) {
            assert!((a - b).abs() <= b.abs() * 1e-15);
        }

        // nnzero == 0 must emit two empty lines (INDFMT and use_VALFMT) and roundtrip
        let empty =
            write_hbcode1(2, 2, 0, &[], &[], &[1, 1, 1]).expect("empty");
        assert!(empty.ends_with("       1       1       1\n\n\n"));
        let parsed_empty = read_hbcode1(&empty).expect("read empty");
        assert_eq!(parsed_empty.nnzero, 0);
        assert_eq!(parsed_empty.values, [] as [f64; 0]);

        // Fixed-width packed values & indices must parse without spaces and reject unformatted fallback
        let packed = format!(
            "{:72}{:8}\n{:14}{:14}{:14}{:14}{:14}\n{:<3}{:11}{:14}{:14}{:14}{:14}\n{:<16}{:<16}{:<20}{:<20}\n{:4}{:4}{:4}\n{:3}{:3}\n-1.500E+00+2.500E+00\n",
            "", "", 6, 1, 1, 1, 0, "RUA", "", 2, 2, 2, 0, "(3I4)", "(2I3)", "(2E10.3)", "",
            1, 2, 3, 1, 2
        );
        let parsed_packed = read_hbcode1(&packed).expect("packed fixed width");
        assert_eq!(parsed_packed.colptr, [1, 2, 3]);
        assert_eq!(parsed_packed.rowind, [1, 2]);
        assert_eq!(parsed_packed.values, [-1.5, 2.5]);

        let unaligned_ints = format!(
            "{:72}{:8}\n{:14}{:14}{:14}{:14}{:14}\n{:<3}{:11}{:14}{:14}{:14}{:14}\n{:<16}{:<16}{:<20}{:<20}\n1 2 3\n1 2\n1.0 2.0\n",
            "", "", 6, 1, 1, 1, 0, "RUA", "", 2, 2, 2, 0, "(3I4)", "(2I3)", "(2E10.3)", ""
        );
        assert!(matches!(
            read_hbcode1(&unaligned_ints),
            Err(MtxError::ParseError(_))
        ));
    }
}
