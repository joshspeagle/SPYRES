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
    if colind.len() < nzmax || values.len() < nzmax || nz_max[chunk] > nzmax {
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
            values[nz - 1] = val;
            colind[nz - 1] = j;
        }
    }
    nz_per_chunk[chunk] = nz + 1 - nz_start[chunk];
    Ok(())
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
/// Returns [`MtxError::InvalidParameter`] if `n == 0` or `ndim < n`,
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
    if n == 0 || ndim < n {
        return Err(MtxError::InvalidParameter("n must be >= 1 and ndim >= n"));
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
            values[nz] = Quad::from_f64(val);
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
    let normalized = tok.trim().replace(['D', 'd'], "E");
    normalized
        .parse::<f64>()
        .map_err(|_| MtxError::ParseError("invalid HB floating-point token"))
}

fn parse_hb_val_format(hdr4: &str) -> Option<(usize, usize)> {
    let third = hdr4.split('(').nth(3)?.split(')').next()?.trim();
    let kind_idx = third.find(['E', 'e', 'D', 'd', 'F', 'f', 'G', 'g'])?;
    let per_str = &third[..kind_idx];
    let per_start = per_str
        .rfind(|c: char| !c.is_ascii_digit())
        .map_or(0, |idx| idx + 1);
    let per_line: usize = per_str[per_start..].parse().ok()?;
    let width_str = third[kind_idx + 1..].split('.').next()?.trim();
    let width: usize = width_str.parse().ok()?;
    if per_line == 0 || width == 0 {
        return None;
    }
    Some((per_line, width))
}

fn read_int_vec<'a>(
    lines: &mut impl Iterator<Item = &'a str>,
    count: usize,
    label: &'static str,
) -> Result<Vec<usize>, MtxError> {
    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        let row_str = lines.next().ok_or(MtxError::ParseError(label))?;
        for tok in row_str.split_whitespace() {
            if out.len() == count {
                break;
            }
            out.push(
                tok.parse::<usize>()
                    .map_err(|_| MtxError::ParseError(label))?,
            );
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

    let colptr = read_int_vec(&mut lines, ncol + 1, "invalid HB colptr")?;
    let rowind = read_int_vec(&mut lines, nnzero, "invalid HB rowind")?;

    let mut values = Vec::new();
    if valcrd > 0 {
        values.reserve(nnzero);
        let val_fmt = parse_hb_val_format(hdr4);
        while values.len() < nnzero {
            let row_str = lines
                .next()
                .ok_or(MtxError::ParseError("unexpected EOF in HB values"))?;
            let parsed_fixed = if let Some((per_line, width)) = val_fmt {
                if row_str.is_ascii()
                    && !row_str.is_empty()
                    && row_str.len() % width == 0
                    && row_str.len() / width <= per_line
                {
                    let mut fixed = Vec::with_capacity(row_str.len() / width);
                    let mut ok = true;
                    for chunk in row_str.as_bytes().chunks_exact(width) {
                        if let Ok(slot_str) = std::str::from_utf8(chunk) {
                            if let Ok(v) = parse_hb_float_token(slot_str) {
                                fixed.push(v);
                                continue;
                            }
                        }
                        ok = false;
                        break;
                    }
                    if ok {
                        values.extend(fixed);
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            } else {
                false
            };
            if !parsed_fixed {
                for tok in row_str.split_whitespace() {
                    if values.len() == nnzero {
                        break;
                    }
                    values.push(parse_hb_float_token(tok)?);
                }
            }
        }
    }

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
    for chunk in rowind[..nnzero].chunks(12) {
        for &r in chunk {
            let _ = write!(out, "{r:6}");
        }
        let _ = writeln!(out);
    }
    if valcrd > 0 {
        for chunk in values[..nnzero].chunks(5) {
            for &v in chunk {
                let _ = write!(out, "{v:27.16E}");
            }
            let _ = writeln!(out);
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
    fn hbcode1_roundtrip_smoke() {
        let colptr = [1, 3, 4];
        let rowind = [1, 2, 2];
        let values = [2.0, -1.0, 5.0];
        let text =
            mtx_write_hbcode1(2, 3, &values, &rowind, &colptr).expect("write");
        let parsed = read_hbcode1(&text).expect("read");
        assert_eq!(parsed.nrow, 2);
        assert_eq!(parsed.ncol, 2);
        assert_eq!(parsed.nnzero, 3);
        assert_eq!(parsed.colptr, colptr);
        assert_eq!(parsed.rowind, rowind);
        for (a, b) in parsed.values.iter().zip(values.iter()) {
            assert!((a - b).abs() < 1e-15);
        }
    }
}
