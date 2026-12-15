// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-exact (`to_bits()`, 0-ULP) MESA 26.4.1 oracle verification for module `mtx` (#1528).
//!
//! Variable names in test dispatchers mirror the upstream Fortran driver in
//! `benchmarks/fortran_mesa/mtx_r2_oracles/`.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines
)]

use spyres_math::Quad;
use spyres_mtx::band::{band_to_dense, dense_to_band};
use spyres_mtx::bcyclic::{
    bcyclic_factor, bcyclic_solve, solve_block_tridiag_bcyclic,
};
use spyres_mtx::bcyclic_mesa::{
    bcyclic_factor as mesa_bcyclic_factor, OddStorage,
};
use spyres_mtx::block_io::{
    parse_block_tridiagonal_text, write_block_tridiagonal_text,
};
use spyres_mtx::block_tridiag::{
    block_dble_mv, block_multiply_xa, clip_block, clip_blocks,
    lu_factored_block_dble_mv,
};
use spyres_mtx::dgbsvx::{
    dgbsvx_banded_from_bands, dgbsvx_block_tridiagonal, mtx_dgbsvx_banded,
    mtx_dgbsvx_banded_pc, mtx_dgbsvx_block_tridiagonal,
    mtx_dgbsvx_block_tridiagonal_padded, mtx_dgbsvx_block_tridiagonal_pc,
};
use spyres_mtx::mtx_decsol_unwired::{
    bcyclic_dble_decsolblk, bcyclic_dble_work_sizes,
    copy_all_to_3point_jacobian, copy_one_to_3point_jacobian, lapack_decbc,
    lapack_decc, lapack_decsol, lapack_decsolc, lapack_solbc, lapack_solc,
    lapack_work_sizes, lapack_zwork_sizes, tridiag_work_sizes,
    tridiag_zwork_sizes,
};
use spyres_mtx::mtx_rcond::{mtx_rcond, mtx_rcond_banded};
use spyres_mtx::mtx_solve_unwired as inc;
use spyres_mtx::mtx_solve_unwired::{
    my_getf2_n4, my_getf2_n5, my_getf2_no_pivot, my_getrs1_n4, my_getrs1_n5,
    my_getrs1_no_pivot, my_getrs_no_pivot, qrdcmp, qrsolv,
};
use spyres_mtx::mtx_support_unwired::{
    dense_to_col_with_diag_0_based_qp, do_chunk_band_to_row_sparse,
    do_dense_to_col_sparse_0_based_qp, mtx_write_hbcode1, read_hbcode1,
    write_hbcode1,
};
use spyres_mtx::my_lapack95_unwired as l95;
use spyres_mtx::my_lapack95_unwired::{
    my_gemm0, my_getf2_4_by_4, my_getf2_5_by_5, my_getrs_4_by_1,
    my_getrs_4_by_4, my_getrs_5_by_1, my_getrs_5_by_5, my_laswp,
    my_laswp_4_by_1, my_laswp_4_by_4, my_laswp_5_by_1, my_laswp_5_by_5,
};
use spyres_mtx::precond::{
    compute_band_preconditioner, compute_block_left_preconditioner,
    compute_block_preconditioner,
};
use spyres_mtx::sparse::{
    col_sparse_0_based_to_dense, column_sparse_to_dense, dense_to_col_0_based,
    dense_to_col_sparse, dense_to_col_sparse_with_diag,
    dense_to_col_with_diag_0_based, dense_to_row_0_based, dense_to_row_sparse,
    dense_to_row_sparse_with_diag, dense_to_row_with_diag_0_based,
    dense_to_sparse_with_diag, row_sparse_to_dense,
};
use spyres_mtx::zlapack_unwired::Cplx;
use spyres_mtx::{
    band_to_col_sparse_with_diag, band_to_column_sparse,
    band_to_column_sparse_fortran, band_to_row_sparse,
    band_to_row_sparse_with_diag, column_sparse_to_band,
    dense_to_sparse_fortran, find_loc_in_sparse, row_sparse_to_band,
};
use spyres_mtx::{
    decsol_option, decsol_option_str, is_block_tridiagonal_decsol, MtxError,
    SparseFormat,
};
use spyres_mtx::{
    find_loc_in_column_0_based_fortran, find_loc_in_sparse_fortran,
};
use spyres_mtx::{
    lu_factored_square_mm, lu_factored_square_mv, multiply_xa,
    multiply_xa_plus_c,
};

const MTX_R2_ORACLES_TSV: &str = include_str!(
    "../../../../benchmarks/fortran_mesa/mtx_r2_oracles/mesa_26_4_1_mtx_r2_oracles.tsv"
);

#[derive(Clone, Debug)]
struct Row {
    routine: String,
    case_id: String,
    status: i32,
    params: Vec<isize>,
    in_ints: Vec<isize>,
    in_hex: String,
    out_ints: Vec<isize>,
    out_hex: String,
}

fn parse_ints(s: &str) -> Vec<isize> {
    if s == "-" || s.is_empty() {
        return Vec::new();
    }
    s.split(',')
        .map(|tok| tok.parse::<isize>().expect("integer token"))
        .collect()
}

fn parse_u64s(s: &str) -> Vec<u64> {
    if s == "-" || s.is_empty() {
        return Vec::new();
    }
    s.split(',')
        .map(|tok| u64::from_str_radix(tok, 16).expect("Z16.16 token"))
        .collect()
}

fn parse_u128s(s: &str) -> Vec<u128> {
    if s == "-" || s.is_empty() {
        return Vec::new();
    }
    s.split(',')
        .map(|tok| u128::from_str_radix(tok, 16).expect("Z32.32 token"))
        .collect()
}

fn parse_bytes(s: &str) -> Vec<u8> {
    if s == "-" || s.is_empty() {
        return Vec::new();
    }
    assert!(s.len().is_multiple_of(2), "even hex byte length");
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex byte"))
        .collect()
}

fn f64s(bits: &[u64]) -> Vec<f64> {
    bits.iter().copied().map(f64::from_bits).collect()
}

fn parse_rows() -> Vec<Row> {
    let mut out = Vec::new();
    for line in MTX_R2_ORACLES_TSV.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        assert_eq!(cols.len(), 8, "expected 8 TSV columns in line: {trimmed}");
        out.push(Row {
            routine: cols[0].to_string(),
            case_id: cols[1].to_string(),
            status: cols[2].parse::<i32>().expect("status i32"),
            params: parse_ints(cols[3]),
            in_ints: parse_ints(cols[4]),
            in_hex: cols[5].to_string(),
            out_ints: parse_ints(cols[6]),
            out_hex: cols[7].to_string(),
        });
    }
    out
}

fn cm_to_rm_dense(n: usize, ndim: usize, cm: &[f64]) -> Vec<f64> {
    let mut rm = vec![0.0_f64; n * ndim];
    for i in 0..n {
        for j in 0..n {
            rm[i * ndim + j] = cm[i + j * ndim];
        }
    }
    rm
}

fn rm_to_cm_dense(n: usize, ndim: usize, rm: &[f64]) -> Vec<f64> {
    let mut cm = vec![0.0_f64; ndim * n];
    for j in 0..n {
        for i in 0..n {
            cm[i + j * ndim] = rm[i * ndim + j];
        }
    }
    cm
}

fn cm_to_rm_band(ldab: usize, n: usize, cm: &[f64]) -> Vec<f64> {
    let mut rm = vec![0.0_f64; ldab * n];
    for r in 0..ldab {
        for j in 0..n {
            rm[r * n + j] = cm[r + j * ldab];
        }
    }
    rm
}

fn rm_to_cm_band(ldab: usize, n: usize, rm: &[f64]) -> Vec<f64> {
    let mut cm = vec![0.0_f64; ldab * n];
    for j in 0..n {
        for r in 0..ldab {
            cm[r + j * ldab] = rm[r * n + j];
        }
    }
    cm
}

fn cm_blocks_to_rm(nvar: usize, nz: usize, cm: &[f64]) -> Vec<f64> {
    let blk_sz = nvar * nvar;
    let mut rm = vec![0.0_f64; blk_sz * nz];
    for k in 0..nz {
        for i in 0..nvar {
            for j in 0..nvar {
                rm[k * blk_sz + i * nvar + j] = cm[k * blk_sz + i + j * nvar];
            }
        }
    }
    rm
}

fn rm_blocks_to_cm(nvar: usize, nz: usize, rm: &[f64]) -> Vec<f64> {
    let blk_sz = nvar * nvar;
    let mut cm = vec![0.0_f64; blk_sz * nz];
    for k in 0..nz {
        for j in 0..nvar {
            for i in 0..nvar {
                cm[k * blk_sz + i + j * nvar] = rm[k * blk_sz + i * nvar + j];
            }
        }
    }
    cm
}

fn check_u64_slice(
    ctx: &str,
    got: &[f64],
    want_bits: &[u64],
) -> Result<(), String> {
    if got.len() != want_bits.len() {
        return Err(format!(
            "{ctx}: len mismatch got {} != want {}",
            got.len(),
            want_bits.len()
        ));
    }
    for (idx, (g, &w)) in got.iter().zip(want_bits.iter()).enumerate() {
        let gb = g.to_bits();
        if gb != w {
            return Err(format!(
                "{ctx}[{idx}]: bit mismatch got 0x{gb:016X} != want 0x{w:016X}"
            ));
        }
    }
    Ok(())
}

fn check_usize_slice(
    ctx: &str,
    got: &[usize],
    want: &[isize],
) -> Result<(), String> {
    if got.len() != want.len() {
        return Err(format!(
            "{ctx}: int len mismatch got {} != want {}",
            got.len(),
            want.len()
        ));
    }
    for (idx, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        if g as isize != w {
            return Err(format!(
                "{ctx}[{idx}]: int mismatch got {g} != want {w}"
            ));
        }
    }
    Ok(())
}

fn check_i32_slice(
    ctx: &str,
    got: &[i32],
    want: &[isize],
) -> Result<(), String> {
    if got.len() != want.len() {
        return Err(format!(
            "{ctx}: i32 len mismatch got {} != want {}",
            got.len(),
            want.len()
        ));
    }
    for (idx, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        if i64::from(g) != w as i64 {
            return Err(format!(
                "{ctx}[{idx}]: i32 mismatch got {g} != want {w}"
            ));
        }
    }
    Ok(())
}

fn check_band_dense_ops(r: &Row) -> Result<(), String> {
    let ctx = format!("{}::{}", r.routine, r.case_id);
    let in_bits = parse_u64s(&r.in_hex);
    let in_v = f64s(&in_bits);
    let want_bits = parse_u64s(&r.out_hex);
    let p: Vec<usize> = r.params.iter().map(|&v| v as usize).collect();

    match r.routine.as_str() {
        "do_dense_to_band" | "dense_to_band" => {
            let (n, ndim, ml, mu, ldab) = (p[0], p[1], p[2], p[3], p[4]);
            let a_rm = cm_to_rm_dense(n, ndim, &in_v);
            let mut ab_rm =
                vec![f64::from_bits(0x7FF4_0000_0000_0000); ldab * n];
            let res = dense_to_band(n, ndim, &a_rm, ml, mu, &mut ab_rm, ldab);
            if r.status != 0 {
                return if res.is_err() {
                    Ok(())
                } else {
                    Err(format!("{ctx}: expected Err for ierr={}", r.status))
                };
            }
            res.map_err(|e| format!("{ctx}: {e:?}"))?;
            let ab_cm = rm_to_cm_band(ldab, n, &ab_rm);
            check_u64_slice(&ctx, &ab_cm, &want_bits)
        }
        "do_band_to_dense" | "band_to_dense" => {
            let (n, ml, mu, ldab, ndim) = (p[0], p[1], p[2], p[3], p[4]);
            let ab_rm = cm_to_rm_band(ldab, n, &in_v);
            let mut a_rm =
                vec![f64::from_bits(0x7FF4_0000_0000_0000); n * ndim];
            let res = band_to_dense(n, ml, mu, &ab_rm, ldab, ndim, &mut a_rm);
            if r.status != 0 {
                return if res.is_err() {
                    Ok(())
                } else {
                    Err(format!("{ctx}: expected Err for ierr={}", r.status))
                };
            }
            res.map_err(|e| format!("{ctx}: {e:?}"))?;
            let a_cm = rm_to_cm_dense(n, ndim, &a_rm);
            check_u64_slice(&ctx, &a_cm, &want_bits)
        }
        "do_band_to_column_sparse"
        | "band_to_column_sparse"
        | "band_to_col_sparse_with_diag" => {
            let (n, ml, mu, ldab, nzmax) = (p[0], p[1], p[2], p[3], p[4]);
            let diags = r.routine == "band_to_col_sparse_with_diag"
                || (p.len() > 5 && p[5] == 1);
            let ab_rm = cm_to_rm_band(ldab, n, &in_v);
            let mut colptr = vec![0_usize; n + 1];
            let mut rowind = vec![0_usize; nzmax];
            let mut vals = vec![0.0_f64; nzmax];
            let res = if diags {
                band_to_col_sparse_with_diag(
                    n,
                    ml,
                    mu,
                    &ab_rm,
                    ldab,
                    nzmax,
                    &mut colptr,
                    &mut rowind,
                    &mut vals,
                )
            } else {
                band_to_column_sparse(
                    n,
                    ml,
                    mu,
                    &ab_rm,
                    ldab,
                    nzmax,
                    &mut colptr,
                    &mut rowind,
                    &mut vals,
                )
            };
            if r.status < 0 {
                let (nz_f, ierr_f) = band_to_column_sparse_fortran(
                    n,
                    ml,
                    mu,
                    &ab_rm,
                    ldab,
                    nzmax,
                    &mut colptr,
                    &mut rowind,
                    &mut vals,
                    diags,
                )
                .map_err(|e| format!("{ctx}: {e:?}"))?;
                if nz_f.is_some() || ierr_f != r.status {
                    return Err(format!(
                        "{ctx}: fortran ({nz_f:?}, {ierr_f}), expected (None, {})",
                        r.status
                    ));
                }
                return if res.is_err() {
                    Ok(())
                } else {
                    Err(format!("{ctx}: expected Err"))
                };
            }
            if r.status > 0 {
                let (nz_f, ierr_f) = band_to_column_sparse_fortran(
                    n,
                    ml,
                    mu,
                    &ab_rm,
                    ldab,
                    nzmax,
                    &mut colptr,
                    &mut rowind,
                    &mut vals,
                    diags,
                )
                .map_err(|e| format!("{ctx}: {e:?}"))?;
                if nz_f != Some(r.out_ints[0] as usize) || ierr_f != r.status {
                    return Err(format!(
                        "{ctx}: fortran ({nz_f:?}, {ierr_f}) vs ({}, {})",
                        r.out_ints[0], r.status
                    ));
                }
                let stop_col = r.status as usize;
                check_usize_slice(
                    &ctx,
                    &colptr[..stop_col],
                    &r.out_ints[1..=stop_col],
                )?;
                check_usize_slice(&ctx, &rowind, &r.out_ints[n + 2..])?;
                check_u64_slice(&ctx, &vals, &want_bits)?;
                return match res {
                    Err(MtxError::CapacityExceeded(col))
                        if col as i32 == r.status =>
                    {
                        Ok(())
                    }
                    other => Err(format!(
                        "{ctx}: expected CapacityExceeded({}), got {other:?}",
                        r.status
                    )),
                };
            }
            let nz = res.map_err(|e| format!("{ctx}: {e:?}"))?;
            assert_eq!(nz as isize, r.out_ints[0], "{ctx} nz");
            check_usize_slice(&ctx, &colptr, &r.out_ints[1..=n + 1])?;
            check_usize_slice(&ctx, &rowind[..nz], &r.out_ints[n + 2..])?;
            check_u64_slice(&ctx, &vals[..nz], &want_bits)
        }
        "do_band_to_row_sparse"
        | "band_to_row_sparse"
        | "band_to_row_sparse_with_diag" => {
            let (n, ml, mu, ldab, nzmax) = (p[0], p[1], p[2], p[3], p[4]);
            let diags = r.routine == "band_to_row_sparse_with_diag"
                || (p.len() > 5 && p[5] == 1);
            let ab_rm = cm_to_rm_band(ldab, n, &in_v);
            let mut rowptr = vec![0_usize; n + 1];
            let mut colind = vec![0_usize; nzmax];
            let mut vals = vec![0.0_f64; nzmax];
            let res = if diags {
                band_to_row_sparse_with_diag(
                    n,
                    ml,
                    mu,
                    &ab_rm,
                    ldab,
                    nzmax,
                    &mut rowptr,
                    &mut colind,
                    &mut vals,
                )
            } else {
                band_to_row_sparse(
                    n,
                    ml,
                    mu,
                    &ab_rm,
                    ldab,
                    nzmax,
                    &mut rowptr,
                    &mut colind,
                    &mut vals,
                )
            };
            if r.status != 0 {
                return if res.is_err() {
                    Ok(())
                } else {
                    Err(format!("{ctx}: expected Err"))
                };
            }
            let nz = res.map_err(|e| format!("{ctx}: {e:?}"))?;
            assert_eq!(nz as isize, r.out_ints[0], "{ctx} nz");
            check_usize_slice(&ctx, &rowptr, &r.out_ints[1..=n + 1])?;
            check_usize_slice(&ctx, &colind[..nz], &r.out_ints[n + 2..])?;
            check_u64_slice(&ctx, &vals[..nz], &want_bits)
        }
        "do_chunk_band_to_row_sparse" => {
            let (chunk, ldab, n, nzmax, ml, mu, idiag, diags) =
                (p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7] == 1);
            let nz_start: Vec<usize> =
                r.in_ints[0..4].iter().map(|&v| v as usize).collect();
            let nz_max_c: Vec<usize> =
                r.in_ints[4..8].iter().map(|&v| v as usize).collect();
            let i_lo: Vec<usize> =
                r.in_ints[8..12].iter().map(|&v| v as usize).collect();
            let i_hi: Vec<usize> =
                r.in_ints[12..16].iter().map(|&v| v as usize).collect();
            let ab_rm = cm_to_rm_band(ldab, n, &in_v);
            let mut nz_per_chunk = [0_usize; 4];
            let mut rowptr = vec![0_usize; n + 1];
            let mut colind = vec![0_usize; nzmax];
            let mut vals = vec![0.0_f64; nzmax];
            let k = chunk - 1;
            let ierr = match do_chunk_band_to_row_sparse(
                k,
                ldab,
                n,
                nzmax,
                &mut nz_per_chunk,
                &nz_start,
                &nz_max_c,
                ml,
                mu,
                idiag,
                diags,
                &i_lo,
                &i_hi,
                &ab_rm,
                &mut rowptr,
                &mut colind,
                &mut vals,
            ) {
                Ok(()) => 0_isize,
                Err(MtxError::CapacityExceeded(i)) => i as isize,
                Err(e) => return Err(format!("{ctx}: {e:?}")),
            };
            if ierr != r.status as isize {
                return Err(format!(
                    "{ctx}: ierr got {ierr} != want {}",
                    r.status
                ));
            }
            if ierr == 0 {
                let cnt = nz_per_chunk[k];
                let rlen = i_hi[k] + 1 - i_lo[k];
                assert_eq!(cnt as isize, r.out_ints[0], "{ctx} nz_per_chunk");
                check_usize_slice(
                    &ctx,
                    &rowptr[i_lo[k] - 1..i_hi[k]],
                    &r.out_ints[1..=rlen],
                )?;
                let s0 = nz_start[k] - 1;
                check_usize_slice(
                    &ctx,
                    &colind[s0..s0 + cnt],
                    &r.out_ints[1 + rlen..],
                )?;
                check_u64_slice(&ctx, &vals[s0..s0 + cnt], &want_bits)?;
            }
            Ok(())
        }
        "do_multiply_xa" | "multiply_xa" => {
            let m = p[0];
            let a_rm = cm_to_rm_dense(m, m, &in_v[..m * m]);
            let x = &in_v[m * m..];
            let mut out = vec![0.0_f64; m];
            multiply_xa(m, &a_rm, x, &mut out)
                .map_err(|e| format!("{ctx}: {e:?}"))?;
            check_u64_slice(&ctx, &out, &want_bits)
        }
        "do_multiply_xa_plus_c" => {
            let m = p[0];
            let a_rm = cm_to_rm_dense(m, m, &in_v[..m * m]);
            let x = &in_v[m * m..m * m + m];
            let cvec = &in_v[m * m + m..];
            let mut out = vec![0.0_f64; m];
            multiply_xa_plus_c(m, &a_rm, x, cvec, &mut out)
                .map_err(|e| format!("{ctx}: {e:?}"))?;
            check_u64_slice(&ctx, &out, &want_bits)
        }
        "do_LU_factored_square_mv" => {
            let m = p[0];
            let ipiv: Vec<usize> =
                r.in_ints.iter().map(|&v| (v - 1) as usize).collect();
            let lu_rm = cm_to_rm_dense(m, m, &in_v[..m * m]);
            let x = &in_v[m * m..];
            let mut y = vec![0.0_f64; m];
            lu_factored_square_mv(m, &lu_rm, &ipiv, x, &mut y)
                .map_err(|e| format!("{ctx}: {e:?}"))?;
            check_u64_slice(&ctx, &y, &want_bits)
        }
        "do_LU_factored_square_mm" => {
            let m = p[0];
            let ipiv: Vec<usize> =
                r.in_ints.iter().map(|&v| (v - 1) as usize).collect();
            let lu_rm = cm_to_rm_dense(m, m, &in_v[..m * m]);
            let b_rm = cm_to_rm_dense(m, m, &in_v[m * m..2 * m * m]);
            let mut c_rm = vec![0.0_f64; m * m];
            lu_factored_square_mm(m, &lu_rm, &ipiv, &b_rm, &mut c_rm)
                .map_err(|e| format!("{ctx}: {e:?}"))?;
            let c_cm = rm_to_cm_dense(m, m, &c_rm);
            check_u64_slice(&ctx, &c_cm, &want_bits)
        }
        "do_clip_block" => {
            let m = p[0];
            let lim = in_v[0];
            let mut dmat_rm = cm_to_rm_dense(m, m, &in_v[1..]);
            let nnz = clip_block(m, lim, &mut dmat_rm)
                .map_err(|e| format!("{ctx}: {e:?}"))?;
            if nnz as isize != r.out_ints[0] {
                return Err(format!(
                    "{ctx}: nnz got {nnz} != want {}",
                    r.out_ints[0]
                ));
            }
            let dmat_cm = rm_to_cm_dense(m, m, &dmat_rm);
            check_u64_slice(&ctx, &dmat_cm, &want_bits)
        }
        "do_clip_blocks" => {
            let m = p[0];
            let mm = m * m;
            let lim = in_v[0];
            let mut l_rm = cm_to_rm_dense(m, m, &in_v[1..=mm]);
            let mut d_rm = cm_to_rm_dense(m, m, &in_v[(1 + mm)..=(2 * mm)]);
            let mut u_rm = cm_to_rm_dense(m, m, &in_v[(1 + 2 * mm)..=(3 * mm)]);
            let (dnnz, tnnz) =
                clip_blocks(m, lim, &mut l_rm, &mut d_rm, &mut u_rm)
                    .map_err(|e| format!("{ctx}: {e:?}"))?;
            if dnnz as isize != r.out_ints[0] || tnnz as isize != r.out_ints[1]
            {
                return Err(format!(
                    "{ctx}: nnz ({dnnz},{tnnz}) != ({},{})",
                    r.out_ints[0], r.out_ints[1]
                ));
            }
            let mut all_cm = Vec::with_capacity(3 * mm);
            all_cm.extend(rm_to_cm_dense(m, m, &l_rm));
            all_cm.extend(rm_to_cm_dense(m, m, &d_rm));
            all_cm.extend(rm_to_cm_dense(m, m, &u_rm));
            check_u64_slice(&ctx, &all_cm, &want_bits)
        }
        _ => unreachable!(),
    }
}

fn check_sparse_find(r: &Row) -> Result<(), String> {
    let ctx = format!("{}::{}", r.routine, r.case_id);
    if r.routine == "do_dense_to_col_sparse_0_based_qp"
        || r.routine == "dense_to_col_with_diag_0_based_qp"
    {
        let p: Vec<usize> = r.params.iter().map(|&v| v as usize).collect();
        let (n, ndim, nzmax) = (p[0], p[1], p[2]);
        let in_bits = parse_u64s(&r.in_hex);
        let in_v = f64s(&in_bits);
        let want_q = parse_u128s(&r.out_hex);
        let mut a_rm = vec![0.0_f64; n * ndim];
        for i in 0..n {
            for j in 0..n {
                a_rm[i * ndim + j] = in_v[i + j * ndim];
            }
        }
        let mut colptr = vec![0_usize; n + 1];
        let mut rowind = vec![0_usize; nzmax];
        let mut qvals = vec![Quad::ZERO; nzmax];
        let res = if r.routine == "dense_to_col_with_diag_0_based_qp" {
            dense_to_col_with_diag_0_based_qp(
                n,
                ndim,
                &a_rm,
                nzmax,
                &mut colptr,
                &mut rowind,
                &mut qvals,
            )
        } else {
            do_dense_to_col_sparse_0_based_qp(
                n,
                ndim,
                &a_rm,
                nzmax,
                &mut colptr,
                &mut rowind,
                &mut qvals,
                p[3] == 1,
            )
        };
        if r.status > 0 {
            return match res {
                Err(MtxError::CapacityExceeded(col))
                    if col as i32 == r.status =>
                {
                    Ok(())
                }
                other => Err(format!(
                    "{ctx}: expected CapacityExceeded({}), got {other:?}",
                    r.status
                )),
            };
        }
        let nz = res.map_err(|e| format!("{ctx}: {e:?}"))?;
        assert_eq!(nz as isize, r.out_ints[0], "{ctx} nz");
        check_usize_slice(&ctx, &colptr, &r.out_ints[1..=n + 1])?;
        check_usize_slice(&ctx, &rowind[..nz], &r.out_ints[n + 2..])?;
        assert_eq!(nz, want_q.len(), "{ctx} qlen");
        for i in 0..nz {
            if qvals[i].to_bits() != want_q[i] {
                return Err(format!(
                    "{ctx}[{i}]: qp mismatch {:032X} != {:032X}",
                    qvals[i].to_bits(),
                    want_q[i]
                ));
            }
        }
        return Ok(());
    }

    if r.routine.starts_with("find_loc_") {
        let p = &r.params;
        let in_ints: Vec<usize> =
            r.in_ints.iter().map(|&v| v as usize).collect();
        let (fmt, n, nz, row, col, hint) = if r.routine == "find_loc_in_sparse"
        {
            let fmt = match p[0] {
                0 => SparseFormat::CompressedColumnSparse,
                1 => SparseFormat::CompressedRowSparse,
                2 => SparseFormat::CompressedColSparse0Based,
                3 => SparseFormat::CompressedRowSparse0Based,
                other => {
                    return Err(format!("{ctx}: unexpected format {other}"));
                }
            };
            (fmt, p[1] as usize, p[2] as usize, p[3], p[4], p[5])
        } else {
            let fmt = match r.routine.as_str() {
                "find_loc_in_column_sparse" => {
                    SparseFormat::CompressedColumnSparse
                }
                "find_loc_in_column_0_based" => {
                    SparseFormat::CompressedColSparse0Based
                }
                "find_loc_in_row_sparse" => SparseFormat::CompressedRowSparse,
                "find_loc_in_row_0_based" => {
                    SparseFormat::CompressedRowSparse0Based
                }
                _ => unreachable!(),
            };
            (fmt, p[0] as usize, p[1] as usize, p[2], p[3], p[4])
        };
        // Fortran-integer transcription: (k, ierr) including the DO-variable
        // value of k on failure (mtx_formats.dek:237-350).
        {
            let isparse = match fmt {
                SparseFormat::CompressedColumnSparse => 0,
                SparseFormat::CompressedRowSparse => 1,
                SparseFormat::CompressedColSparse0Based => 2,
                SparseFormat::CompressedRowSparse0Based => 3,
            };
            let all: Vec<i64> = r.in_ints.iter().map(|&v| v as i64).collect();
            let (ia, ja) = all.split_at(n + 1);
            let (k, ierr) = if r.routine == "find_loc_in_column_0_based" {
                let (k, e) = find_loc_in_column_0_based_fortran(
                    n as i64,
                    nz as i64,
                    ia,
                    ja,
                    row as i64,
                    col as i64,
                    hint as i64,
                )
                .map_err(|e| format!("{ctx}: {e:?}"))?;
                (Some(k), e)
            } else {
                find_loc_in_sparse_fortran(
                    isparse,
                    n as i64,
                    nz as i64,
                    ia,
                    ja,
                    row as i64,
                    col as i64,
                    hint as i64,
                )
                .map_err(|e| format!("{ctx}: {e:?}"))?
            };
            if ierr != r.status || k != Some(r.out_ints[0] as i64) {
                return Err(format!(
                    "{ctx}: fortran (k, ierr) = ({k:?}, {ierr})"
                ));
            }
        }
        let ptr = &in_ints[..=n];
        let ind = &in_ints[n + 1..];
        if row < 0 || col < 0 {
            return Err(format!("{ctx}: negative row/col"));
        }
        let hint_opt = if hint >= 0 { Some(hint as usize) } else { None };
        let res = find_loc_in_sparse(
            fmt,
            n,
            nz,
            ptr,
            ind,
            row as usize,
            col as usize,
            hint_opt,
        )
        .map_err(|e| format!("{ctx}: {e:?}"))?;
        if r.status == -1 {
            return match res {
                None => Ok(()),
                Some(k) => Err(format!("{ctx}: expected None, got Some({k})")),
            };
        }
        return match res {
            Some(k) if k as isize == r.out_ints[0] => Ok(()),
            other => Err(format!(
                "{ctx}: expected Some({}), got {other:?}",
                r.out_ints[0]
            )),
        };
    }

    let in_bits = parse_u64s(&r.in_hex);
    let in_v = f64s(&in_bits);
    let want_bits = parse_u64s(&r.out_hex);
    let p: Vec<usize> = r
        .params
        .iter()
        .map(|&v| if v < 0 { 0 } else { v as usize })
        .collect();

    match r.routine.as_str() {
        "do_dense_to_col_sparse_0_based"
        | "dense_to_col_0_based"
        | "dense_to_col_with_diag_0_based"
        | "do_dense_to_column_sparse"
        | "dense_to_col_sparse_with_diag"
        | "do_dense_to_row_sparse"
        | "dense_to_row_sparse"
        | "dense_to_row_sparse_with_diag"
        | "do_dense_to_row_sparse_0_based"
        | "dense_to_row_0_based"
        | "dense_to_row_with_diag_0_based" => {
            let (n, ndim, nzmax) = (p[0], p[1], p[2]);
            let a_rm = cm_to_rm_dense(n, ndim, &in_v);
            let mut ptr = vec![0_usize; n + 1];
            let mut ind = vec![0_usize; nzmax];
            let mut vals = vec![0.0_f64; nzmax];
            let res = match r.routine.as_str() {
                "do_dense_to_col_sparse_0_based" | "dense_to_col_0_based" => {
                    dense_to_col_0_based(
                        n, ndim, &a_rm, nzmax, &mut ptr, &mut ind, &mut vals,
                    )
                }
                "dense_to_col_with_diag_0_based" => {
                    dense_to_col_with_diag_0_based(
                        n, ndim, &a_rm, nzmax, &mut ptr, &mut ind, &mut vals,
                    )
                }
                "do_dense_to_column_sparse" => dense_to_col_sparse(
                    n, ndim, &a_rm, nzmax, &mut ptr, &mut ind, &mut vals,
                ),
                "dense_to_col_sparse_with_diag" => {
                    dense_to_col_sparse_with_diag(
                        n, ndim, &a_rm, nzmax, &mut ptr, &mut ind, &mut vals,
                    )
                }
                "do_dense_to_row_sparse" | "dense_to_row_sparse" => {
                    dense_to_row_sparse(
                        n, ndim, &a_rm, nzmax, &mut ptr, &mut ind, &mut vals,
                    )
                }
                "dense_to_row_sparse_with_diag" => {
                    dense_to_row_sparse_with_diag(
                        n, ndim, &a_rm, nzmax, &mut ptr, &mut ind, &mut vals,
                    )
                }
                "do_dense_to_row_sparse_0_based" | "dense_to_row_0_based" => {
                    dense_to_row_0_based(
                        n, ndim, &a_rm, nzmax, &mut ptr, &mut ind, &mut vals,
                    )
                }
                "dense_to_row_with_diag_0_based" => {
                    dense_to_row_with_diag_0_based(
                        n, ndim, &a_rm, nzmax, &mut ptr, &mut ind, &mut vals,
                    )
                }
                _ => unreachable!(),
            };
            if r.status > 0 {
                let stop_outer = r.status as usize;
                check_usize_slice(
                    &ctx,
                    &ptr[..stop_outer],
                    &r.out_ints[1..=stop_outer],
                )?;
                check_usize_slice(&ctx, &ind, &r.out_ints[1 + stop_outer..])?;
                check_u64_slice(&ctx, &vals, &want_bits)?;
                let isparse = match r.routine.as_str() {
                    "do_dense_to_column_sparse"
                    | "dense_to_col_sparse_with_diag" => 0,
                    "do_dense_to_row_sparse"
                    | "dense_to_row_sparse"
                    | "dense_to_row_sparse_with_diag" => 1,
                    "do_dense_to_col_sparse_0_based"
                    | "dense_to_col_0_based"
                    | "dense_to_col_with_diag_0_based" => 2,
                    _ => 3,
                };
                let diags_f = r.routine.contains("with_diag")
                    || (p.len() > 3 && p[3] != 0);
                let (nz_f, ierr_f) = dense_to_sparse_fortran(
                    isparse, n, ndim, &a_rm, nzmax, &mut ptr, &mut ind,
                    &mut vals, diags_f,
                )
                .map_err(|e| format!("{ctx}: {e:?}"))?;
                if nz_f != Some(r.out_ints[0] as usize) || ierr_f != r.status {
                    return Err(format!(
                        "{ctx}: fortran ({nz_f:?}, {ierr_f}) vs ({}, {})",
                        r.out_ints[0], r.status
                    ));
                }
                return match res {
                    Err(MtxError::CapacityExceeded(col))
                        if col as i32 == r.status =>
                    {
                        Ok(())
                    }
                    other => Err(format!(
                        "{ctx}: expected CapacityExceeded({}), got {other:?}",
                        r.status
                    )),
                };
            }
            let nz = res.map_err(|e| format!("{ctx}: {e:?}"))?;
            assert_eq!(nz as isize, r.out_ints[0], "{ctx} nz");
            check_usize_slice(&ctx, &ptr, &r.out_ints[1..=n + 1])?;
            check_usize_slice(&ctx, &ind[..nz], &r.out_ints[n + 2..])?;
            check_u64_slice(&ctx, &vals[..nz], &want_bits)
        }
        "dense_to_sparse_with_diag" => {
            let fmt = match r.params[0] {
                0 => SparseFormat::CompressedColumnSparse,
                1 => SparseFormat::CompressedRowSparse,
                2 => SparseFormat::CompressedColSparse0Based,
                3 => SparseFormat::CompressedRowSparse0Based,
                other => return Err(format!("{ctx}: bad ifmt {other}")),
            };
            let (n, ndim, nzmax) = (p[1], p[2], p[3]);
            let a_rm = cm_to_rm_dense(n, ndim, &in_v);
            let mut ptr = vec![0_usize; n + 1];
            let mut ind = vec![0_usize; nzmax];
            let mut vals = vec![0.0_f64; nzmax];
            let nz = dense_to_sparse_with_diag(
                fmt, n, ndim, &a_rm, nzmax, &mut ptr, &mut ind, &mut vals,
            )
            .map_err(|e| format!("{ctx}: {e:?}"))?;
            assert_eq!(nz as isize, r.out_ints[0], "{ctx} nz");
            check_usize_slice(&ctx, &ptr, &r.out_ints[1..=n + 1])?;
            check_usize_slice(&ctx, &ind[..nz], &r.out_ints[n + 2..])?;
            check_u64_slice(&ctx, &vals[..nz], &want_bits)
        }
        "do_column_sparse_to_dense"
        | "column_sparse_to_dense"
        | "do_col_sparse_0_based_to_dense"
        | "col_sparse_0_based_to_dense"
        | "do_row_sparse_to_dense" => {
            let (n, ndim, nz) = (p[0], p[1], p[2]);
            let ptr: Vec<usize> =
                r.in_ints[..=n].iter().map(|&v| v as usize).collect();
            let ind: Vec<usize> =
                r.in_ints[n + 1..].iter().map(|&v| v as usize).collect();
            let mut a_rm =
                vec![f64::from_bits(0x7FF4_0000_0000_0000); n * ndim];
            let res = match r.routine.as_str() {
                "do_column_sparse_to_dense" | "column_sparse_to_dense" => {
                    column_sparse_to_dense(
                        n, ndim, &mut a_rm, nz, &ptr, &ind, &in_v,
                    )
                }
                "do_col_sparse_0_based_to_dense"
                | "col_sparse_0_based_to_dense" => col_sparse_0_based_to_dense(
                    n, ndim, &mut a_rm, nz, &ptr, &ind, &in_v,
                ),
                "do_row_sparse_to_dense" => row_sparse_to_dense(
                    n, ndim, &mut a_rm, nz, &ptr, &ind, &in_v,
                ),
                _ => unreachable!(),
            };
            let ierr = res.map_err(|e| format!("{ctx}: {e:?}"))?;
            if ierr != r.status {
                return Err(format!(
                    "{ctx}: ierr {ierr}, expected {}",
                    r.status
                ));
            }
            let a_cm = rm_to_cm_dense(n, ndim, &a_rm);
            check_u64_slice(&ctx, &a_cm, &want_bits)
        }
        "do_column_sparse_to_band"
        | "column_sparse_to_band"
        | "do_row_sparse_to_band" => {
            let (n, ml, mu, ldab, nz) = (p[0], p[1], p[2], p[3], p[4]);
            let ptr: Vec<usize> =
                r.in_ints[..=n].iter().map(|&v| v as usize).collect();
            let ind: Vec<usize> =
                r.in_ints[n + 1..].iter().map(|&v| v as usize).collect();
            let mut ab_rm =
                vec![f64::from_bits(0x7FF4_0000_0000_0000); ldab * n];
            let res = if r.routine == "do_row_sparse_to_band" {
                row_sparse_to_band(
                    n, ml, mu, &mut ab_rm, ldab, nz, &ptr, &ind, &in_v,
                )
            } else {
                column_sparse_to_band(
                    n, ml, mu, &mut ab_rm, ldab, nz, &ptr, &ind, &in_v,
                )
            };
            let ierr = res.map_err(|e| format!("{ctx}: {e:?}"))?;
            if ierr != r.status {
                return Err(format!(
                    "{ctx}: ierr {ierr}, expected {}",
                    r.status
                ));
            }
            let ab_cm = rm_to_cm_band(ldab, n, &ab_rm);
            check_u64_slice(&ctx, &ab_cm, &want_bits)
        }
        _ => unreachable!(),
    }
}

fn check_precond_dgbsvx_rcond(r: &Row) -> Result<(), String> {
    let ctx = format!("{}::{}", r.routine, r.case_id);
    let in_v = f64s(&parse_u64s(&r.in_hex));
    let want_bits = parse_u64s(&r.out_hex);
    let p: Vec<usize> = r.params.iter().map(|&v| v as usize).collect();

    match r.routine.as_str() {
        "compute_band_preconditioner" => {
            let (n, ku, kl) = (p[0], p[1], p[2]);
            let nb = ku + kl + 1;
            let bands_rm = cm_to_rm_band(nb, n, &in_v);
            let mut pc = vec![0.0_f64; n];
            compute_band_preconditioner(n, kl, ku, &bands_rm, &mut pc)
                .map_err(|e| format!("{ctx}: {e:?}"))?;
            check_u64_slice(&ctx, &pc, &want_bits)
        }
        "compute_block_preconditioner" => {
            let (nblocks, nvar) = (p[0], p[1]);
            let blk_sz = nvar * nvar;
            let off_cnt = blk_sz * nblocks.saturating_sub(1);
            let u_rm = cm_blocks_to_rm(
                nvar,
                nblocks.saturating_sub(1),
                &in_v[..off_cnt],
            );
            let l_rm = cm_blocks_to_rm(
                nvar,
                nblocks.saturating_sub(1),
                &in_v[off_cnt..2 * off_cnt],
            );
            let d_rm = cm_blocks_to_rm(nvar, nblocks, &in_v[2 * off_cnt..]);
            let mut lblk_pad = vec![0.0_f64; blk_sz * nblocks];
            if off_cnt > 0 {
                lblk_pad[blk_sz..blk_sz + off_cnt].copy_from_slice(&l_rm);
            }
            let mut ublk_pad = vec![0.0_f64; blk_sz * nblocks];
            if off_cnt > 0 {
                ublk_pad[..off_cnt].copy_from_slice(&u_rm);
            }
            let mut pc = vec![0.0_f64; nvar * nblocks];
            compute_block_preconditioner(
                nvar, nblocks, &lblk_pad, &d_rm, &ublk_pad, &mut pc,
            )
            .map_err(|e| format!("{ctx}: {e:?}"))?;
            check_u64_slice(&ctx, &pc, &want_bits)
        }
        "compute_block_left_preconditioner" => {
            let (nblocks, nvar) = (p[0], p[1]);
            let blk_sz = nvar * nvar;
            let off_cnt = blk_sz * nblocks.saturating_sub(1);
            let u_rm = cm_blocks_to_rm(
                nvar,
                nblocks.saturating_sub(1),
                &in_v[..off_cnt],
            );
            let l_rm = cm_blocks_to_rm(
                nvar,
                nblocks.saturating_sub(1),
                &in_v[off_cnt..2 * off_cnt],
            );
            let d_rm = cm_blocks_to_rm(
                nvar,
                nblocks,
                &in_v[2 * off_cnt..2 * off_cnt + blk_sz * nblocks],
            );
            let r_pc = &in_v[2 * off_cnt + blk_sz * nblocks..];
            let mut lblk_pad = vec![0.0_f64; blk_sz * nblocks];
            if off_cnt > 0 {
                lblk_pad[blk_sz..blk_sz + off_cnt].copy_from_slice(&l_rm);
            }
            let mut ublk_pad = vec![0.0_f64; blk_sz * nblocks];
            if off_cnt > 0 {
                ublk_pad[..off_cnt].copy_from_slice(&u_rm);
            }
            let mut pc = vec![0.0_f64; nvar * nblocks];
            compute_block_left_preconditioner(
                nvar, nblocks, &lblk_pad, &d_rm, &ublk_pad, r_pc, &mut pc,
            )
            .map_err(|e| format!("{ctx}: {e:?}"))?;
            check_u64_slice(&ctx, &pc, &want_bits)
        }
        "DGBSVX_banded_wrapper" | "DGBSVX_banded_pc" | "DGBSVX_banded" => {
            let (n, ku, kl) = (p[0], p[1], p[2]);
            let nb = ku + kl + 1;
            let bands_rm = cm_to_rm_band(nb, n, &in_v[..nb * n]);
            let b = &in_v[nb * n..];
            let sol = dgbsvx_banded_from_bands(n, kl, ku, &bands_rm, b)
                .map_err(|e| format!("{ctx}: {e:?}"))?;
            if sol.ierr as i32 != r.status {
                return Err(format!(
                    "{ctx}: ierr {} != {}",
                    sol.ierr, r.status
                ));
            }
            match r.routine.as_str() {
                "DGBSVX_banded" => {
                    let (x, ierr) = mtx_dgbsvx_banded(n, ku, kl, &bands_rm, b)
                        .map_err(|e| format!("{ctx}: {e:?}"))?;
                    if ierr != sol.ierr {
                        return Err(format!("{ctx}: wrapper ierr {ierr}"));
                    }
                    check_u64_slice(&ctx, &x, &want_bits)
                }
                "DGBSVX_banded_pc" => {
                    let (mut x, pc, ierr) =
                        mtx_dgbsvx_banded_pc(n, ku, kl, &bands_rm, b)
                            .map_err(|e| format!("{ctx}: {e:?}"))?;
                    if ierr != sol.ierr {
                        return Err(format!("{ctx}: wrapper ierr {ierr}"));
                    }
                    x.extend(pc);
                    check_u64_slice(&ctx, &x, &want_bits)
                }
                _ => {
                    let mut combined = sol.x;
                    combined.extend(sol.row_scale);
                    check_u64_slice(&ctx, &combined, &want_bits)
                }
            }
        }
        "DGBSVX_tridiagonal_wrapper"
        | "DGBSVX_block_tridiagonal"
        | "DGBSVX_block_tridiagonal_pc"
        | "DGBSVX_block_tridiagonal_padded" => {
            let (nblocks, nvar) = (p[0], p[1]);
            let blk_sz = nvar * nvar;
            let off_cnt = blk_sz * (nblocks - 1);
            let u_rm = cm_blocks_to_rm(nvar, nblocks - 1, &in_v[..off_cnt]);
            let l_rm =
                cm_blocks_to_rm(nvar, nblocks - 1, &in_v[off_cnt..2 * off_cnt]);
            let d_rm = cm_blocks_to_rm(
                nvar,
                nblocks,
                &in_v[2 * off_cnt..2 * off_cnt + blk_sz * nblocks],
            );
            let b = &in_v[2 * off_cnt + blk_sz * nblocks..];
            let mut lblk_pad = vec![0.0_f64; blk_sz * nblocks];
            lblk_pad[blk_sz..blk_sz + off_cnt].copy_from_slice(&l_rm);
            let mut ublk_pad = vec![0.0_f64; blk_sz * nblocks];
            ublk_pad[..off_cnt].copy_from_slice(&u_rm);
            let sol = dgbsvx_block_tridiagonal(
                nvar, nblocks, &lblk_pad, &d_rm, &ublk_pad, b,
            )
            .map_err(|e| format!("{ctx}: {e:?}"))?;
            if sol.ierr as i32 != r.status {
                return Err(format!(
                    "{ctx}: ierr {} != {}",
                    sol.ierr, r.status
                ));
            }
            match r.routine.as_str() {
                "DGBSVX_block_tridiagonal" => {
                    let (x, ierr) = mtx_dgbsvx_block_tridiagonal(
                        nvar, nblocks, &u_rm, &l_rm, &d_rm, b,
                    )
                    .map_err(|e| format!("{ctx}: {e:?}"))?;
                    if ierr != sol.ierr {
                        return Err(format!("{ctx}: wrapper ierr {ierr}"));
                    }
                    check_u64_slice(&ctx, &x, &want_bits)
                }
                "DGBSVX_block_tridiagonal_pc" => {
                    let (pc, mut x, ierr) = mtx_dgbsvx_block_tridiagonal_pc(
                        nvar, nblocks, &u_rm, &l_rm, &d_rm, b,
                    )
                    .map_err(|e| format!("{ctx}: {e:?}"))?;
                    if ierr != sol.ierr {
                        return Err(format!("{ctx}: wrapper ierr {ierr}"));
                    }
                    x.extend(pc);
                    check_u64_slice(&ctx, &x, &want_bits)
                }
                "DGBSVX_block_tridiagonal_padded" => {
                    let (mut x, rcond, ierr) =
                        mtx_dgbsvx_block_tridiagonal_padded(
                            nvar, nblocks, &ublk_pad, &lblk_pad, &d_rm, b,
                        )
                        .map_err(|e| format!("{ctx}: {e:?}"))?;
                    if ierr != sol.ierr {
                        return Err(format!("{ctx}: wrapper ierr {ierr}"));
                    }
                    x.push(rcond);
                    check_u64_slice(&ctx, &x, &want_bits)
                }
                "DGBSVX_tridiagonal_wrapper" => {
                    let mut combined = sol.x;
                    combined.extend(sol.row_scale);
                    combined.push(sol.rcond);
                    check_u64_slice(&ctx, &combined, &want_bits)
                }
                _ => unreachable!(),
            }
        }
        _ => unreachable!(),
    }
}

fn check_block_io_opts(r: &Row) -> Result<(), String> {
    let ctx = format!("{}::{}", r.routine, r.case_id);
    match r.routine.as_str() {
        "do_block_dble_mv"
        | "block_dble_mv"
        | "do_LU_factored_block_dble_mv"
        | "do_block_multiply_xa"
        | "block_multiply_xa" => {
            let in_v = f64s(&parse_u64s(&r.in_hex));
            let want_bits = parse_u64s(&r.out_hex);
            let (nvar, nz) = (r.params[0] as usize, r.params[1] as usize);
            let blk_tot = nvar * nvar * nz;
            let l_rm = cm_blocks_to_rm(nvar, nz, &in_v[..blk_tot]);
            let d_rm = cm_blocks_to_rm(nvar, nz, &in_v[blk_tot..2 * blk_tot]);
            let u_rm =
                cm_blocks_to_rm(nvar, nz, &in_v[2 * blk_tot..3 * blk_tot]);
            let b = &in_v[3 * blk_tot..];
            let mut prod = vec![0.0_f64; nvar * nz];
            let res = match r.routine.as_str() {
                "do_block_dble_mv" | "block_dble_mv" => {
                    block_dble_mv(nvar, nz, &l_rm, &d_rm, &u_rm, b, &mut prod)
                }
                "do_LU_factored_block_dble_mv" => {
                    let ipiv: Vec<usize> =
                        r.in_ints.iter().map(|&v| (v - 1) as usize).collect();
                    lu_factored_block_dble_mv(
                        nvar, nz, &l_rm, &d_rm, &u_rm, &ipiv, b, &mut prod,
                    )
                }
                "do_block_multiply_xa" | "block_multiply_xa" => {
                    block_multiply_xa(
                        nvar, nz, &l_rm, &d_rm, &u_rm, b, &mut prod,
                    )
                }
                _ => unreachable!(),
            };
            res.map_err(|e| format!("{ctx}: {e:?}"))?;
            check_u64_slice(&ctx, &prod, &want_bits)
        }
        "write_hbcode1" | "mtx_write_hbcode1" => {
            let in_v = f64s(&parse_u64s(&r.in_hex));
            let want_bytes = parse_bytes(&r.out_hex);
            let (nrow, ncol, nnzero) = if r.routine == "mtx_write_hbcode1" {
                (
                    r.params[0] as usize,
                    r.params[0] as usize,
                    r.params[1] as usize,
                )
            } else {
                (
                    r.params[0] as usize,
                    r.params[1] as usize,
                    r.params[2] as usize,
                )
            };
            let colptr: Vec<usize> =
                r.in_ints[..=ncol].iter().map(|&v| v as usize).collect();
            let rowind: Vec<usize> =
                r.in_ints[ncol + 1..].iter().map(|&v| v as usize).collect();
            let got = if r.routine == "mtx_write_hbcode1" {
                mtx_write_hbcode1(nrow, nnzero, &in_v, &rowind, &colptr)
            } else {
                write_hbcode1(nrow, ncol, nnzero, &in_v, &rowind, &colptr)
            }
            .map_err(|e| format!("{ctx}: {e:?}"))?;
            if got.as_bytes() != want_bytes.as_slice() {
                return Err(format!(
                    "{ctx}: HB text mismatch\ngot:\n{}\nwant:\n{}",
                    got,
                    String::from_utf8_lossy(&want_bytes)
                ));
            }
            Ok(())
        }
        "read_hbcode1" => {
            let text = String::from_utf8(parse_bytes(&r.in_hex))
                .map_err(|e| format!("{ctx}: utf8 {e}"))?;
            let hb =
                read_hbcode1(&text).map_err(|e| format!("{ctx}: {e:?}"))?;
            if hb.nrow as isize != r.out_ints[0]
                || hb.ncol as isize != r.out_ints[1]
                || hb.nnzero as isize != r.out_ints[2]
            {
                return Err(format!("{ctx}: HB header mismatch"));
            }
            let cend = 3 + hb.ncol + 1;
            check_usize_slice(&ctx, &hb.colptr, &r.out_ints[3..cend])?;
            check_usize_slice(&ctx, &hb.rowind, &r.out_ints[cend..])?;
            check_u64_slice(&ctx, &hb.values, &parse_u64s(&r.out_hex))
        }
        "write1_sparse_block"
        | "read1_sparse_block"
        | "write_block_tridiagonal"
        | "mtx_write_block_tridiagonal"
        | "read_block_tridiagonal"
        | "mtx_read_block_tridiagonal" => {
            if r.routine.starts_with("read")
                || r.routine.starts_with("mtx_read")
            {
                let text = String::from_utf8(parse_bytes(&r.in_hex))
                    .map_err(|e| format!("{ctx}: utf8 {e}"))?;
                if r.routine == "read1_sparse_block" {
                    let nvar = r.params[0] as usize;
                    let wrapped = format!("{nvar:12}{:12}\n{text}", 1_usize);
                    let (nv, nz, _l, dblk, _u) =
                        parse_block_tridiagonal_text(&wrapped)
                            .map_err(|e| format!("{ctx}: {e:?}"))?;
                    assert_eq!((nv, nz), (nvar, 1), "{ctx} header");
                    let d_cm = rm_to_cm_dense(nvar, nvar, &dblk);
                    return check_u64_slice(
                        &ctx,
                        &d_cm,
                        &parse_u64s(&r.out_hex),
                    );
                }
                let (nvar, nz, lblk, dblk, ublk) =
                    parse_block_tridiagonal_text(&text)
                        .map_err(|e| format!("{ctx}: {e:?}"))?;
                assert_eq!(nvar as isize, r.out_ints[0]);
                assert_eq!(nz as isize, r.out_ints[1]);
                let mut all_cm = Vec::new();
                all_cm.extend(rm_blocks_to_cm(nvar, nz, &lblk));
                all_cm.extend(rm_blocks_to_cm(nvar, nz, &dblk));
                all_cm.extend(rm_blocks_to_cm(nvar, nz, &ublk));
                return check_u64_slice(&ctx, &all_cm, &parse_u64s(&r.out_hex));
            }
            if r.routine == "write1_sparse_block" {
                let in_v = f64s(&parse_u64s(&r.in_hex));
                let nvar = r.params[0] as usize;
                let d_rm = cm_to_rm_dense(nvar, nvar, &in_v);
                let zeros = vec![0.0_f64; nvar * nvar];
                let full_txt = write_block_tridiagonal_text(
                    nvar, 1, &zeros, &d_rm, &zeros,
                )
                .map_err(|e| format!("{ctx}: {e:?}"))?;
                let got = full_txt
                    .split_once('\n')
                    .ok_or_else(|| format!("{ctx}: missing header newline"))?
                    .1;
                let want_bytes = parse_bytes(&r.out_hex);
                if got.as_bytes() != want_bytes.as_slice() {
                    return Err(format!(
                        "{ctx}: single-block HB text mismatch"
                    ));
                }
                return Ok(());
            }
            let in_v = f64s(&parse_u64s(&r.in_hex));
            let (nvar, nz) = (r.params[0] as usize, r.params[1] as usize);
            let tot = nvar * nvar * nz;
            let l_rm = cm_blocks_to_rm(nvar, nz, &in_v[..tot]);
            let d_rm = cm_blocks_to_rm(nvar, nz, &in_v[tot..2 * tot]);
            let u_rm = cm_blocks_to_rm(nvar, nz, &in_v[2 * tot..]);
            let got =
                write_block_tridiagonal_text(nvar, nz, &l_rm, &d_rm, &u_rm)
                    .map_err(|e| format!("{ctx}: {e:?}"))?;
            let want_bytes = parse_bytes(&r.out_hex);
            if got.as_bytes() != want_bytes.as_slice() {
                return Err(format!("{ctx}: block text mismatch"));
            }
            Ok(())
        }
        "decsol_option" => {
            let s = String::from_utf8(parse_bytes(&r.in_hex)).unwrap();
            let (opt, ierr) = decsol_option(&s);
            if ierr == r.status && opt as isize == r.out_ints[0] {
                Ok(())
            } else {
                Err(format!("{ctx}: got ({opt}, {ierr})"))
            }
        }
        "decsol_option_str" => {
            let (got, ierr) = decsol_option_str(r.params[0] as i32);
            let want = String::from_utf8(parse_bytes(&r.out_hex)).unwrap();
            if got == want && ierr == r.status {
                Ok(())
            } else {
                Err(format!("{ctx}: got {got:?}/{ierr} != want {want:?}"))
            }
        }
        "is_block_tridiagonal_decsol" => {
            let got =
                usize::from(is_block_tridiagonal_decsol(r.params[0] as i32));
            if got as isize == r.out_ints[0] {
                Ok(())
            } else {
                Err(format!("{ctx}: got {got} != want {}", r.out_ints[0]))
            }
        }
        _ => unreachable!(),
    }
}

fn check_my_lapack95(r: &Row) -> Result<(), String> {
    let ctx = format!("{}::{}", r.routine, r.case_id);
    let in_v = f64s(&parse_u64s(&r.in_hex));
    let want_bits = parse_u64s(&r.out_hex);
    let p: Vec<usize> = r.params.iter().map(|&v| v as usize).collect();

    match r.routine.as_str() {
        "my_gemm0" => {
            let (m, n, k, lda, ldb, ldc) = (p[0], p[1], p[2], p[3], p[4], p[5]);
            let a_len = lda * k;
            let b_len = ldb * n;
            let mut c = in_v[a_len + b_len..].to_vec();
            my_gemm0(
                m,
                n,
                k,
                &in_v[..a_len],
                lda,
                &in_v[a_len..a_len + b_len],
                ldb,
                &mut c,
                ldc,
            )
            .map_err(|e| format!("{ctx}: {e:?}"))?;
            check_u64_slice(&ctx, &c, &want_bits)
        }
        "my_laswp" => {
            let (n, lda, k1, k2) = (p[0], p[1], p[2], p[3]);
            let incx = r.params[4];
            let ipiv: Vec<i32> = r.in_ints.iter().map(|&v| v as i32).collect();
            let mut a = in_v;
            my_laswp(n, &mut a, lda, k1, k2, &ipiv, incx)
                .map_err(|e| format!("{ctx}: {e:?}"))?;
            check_u64_slice(&ctx, &a, &want_bits)
        }
        "my_laswp_4_by_1" | "my_laswp_4_by_4" | "my_laswp_5_by_1"
        | "my_laswp_5_by_5" => {
            let lda = p[0];
            let ipiv: Vec<i32> = r.in_ints.iter().map(|&v| v as i32).collect();
            let mut a = in_v;
            match r.routine.as_str() {
                "my_laswp_4_by_1" => my_laswp_4_by_1(&mut a, lda, &ipiv),
                "my_laswp_4_by_4" => my_laswp_4_by_4(&mut a, lda, &ipiv),
                "my_laswp_5_by_1" => my_laswp_5_by_1(&mut a, lda, &ipiv),
                "my_laswp_5_by_5" => my_laswp_5_by_5(&mut a, lda, &ipiv),
                _ => unreachable!(),
            }
            .map_err(|e| format!("{ctx}: {e:?}"))?;
            check_u64_slice(&ctx, &a, &want_bits)
        }
        "my_getf2_4_by_4" | "my_getf2_5_by_5" => {
            let lda = p[0];
            let sfmin = in_v[0];
            let mut a = in_v[1..].to_vec();
            let m = if r.routine == "my_getf2_4_by_4" { 4 } else { 5 };
            let mut ipiv = vec![0_i32; m];
            let info = if m == 4 {
                my_getf2_4_by_4(&mut a, lda, &mut ipiv, sfmin)
            } else {
                my_getf2_5_by_5(&mut a, lda, &mut ipiv, sfmin)
            }
            .map_err(|e| format!("{ctx}: {e:?}"))?;
            if info != r.status {
                return Err(format!(
                    "{ctx}: info got {info} != want {}",
                    r.status
                ));
            }
            check_i32_slice(&ctx, &ipiv, &r.out_ints)?;
            check_u64_slice(&ctx, &a, &want_bits)
        }
        "my_getrs_4_by_1" | "my_getrs_4_by_4" | "my_getrs_5_by_1"
        | "my_getrs_5_by_5" => {
            let (lda, ldb) = (p[0], p[1]);
            let cols = if r.routine.contains("_4_") { 4 } else { 5 };
            let a_len = lda * cols;
            let a = &in_v[..a_len];
            let mut b = in_v[a_len..].to_vec();
            let ipiv: Vec<i32> = r.in_ints.iter().map(|&v| v as i32).collect();
            match r.routine.as_str() {
                "my_getrs_4_by_1" => {
                    my_getrs_4_by_1(a, lda, &ipiv, &mut b, ldb)
                }
                "my_getrs_4_by_4" => {
                    my_getrs_4_by_4(a, lda, &ipiv, &mut b, ldb)
                }
                "my_getrs_5_by_1" => {
                    my_getrs_5_by_1(a, lda, &ipiv, &mut b, ldb)
                }
                "my_getrs_5_by_5" => {
                    my_getrs_5_by_5(a, lda, &ipiv, &mut b, ldb)
                }
                _ => unreachable!(),
            }
            .map_err(|e| format!("{ctx}: {e:?}"))?;
            check_u64_slice(&ctx, &b, &want_bits)
        }
        _ => unreachable!(),
    }
}

fn check_solve_inc(r: &Row) -> Result<(), String> {
    let ctx = format!("{}::{}", r.routine, r.case_id);
    let in_v = f64s(&parse_u64s(&r.in_hex));
    let want_bits = parse_u64s(&r.out_hex);
    let p: Vec<usize> = r.params.iter().map(|&v| v as usize).collect();

    match r.routine.as_str() {
        "inc:my_getf2_n4" | "inc:my_getf2_n5" => {
            let m = if r.routine == "inc:my_getf2_n4" { 4 } else { 5 };
            let mut a = in_v;
            let mut ipiv = vec![0_i32; m];
            let info = if m == 4 {
                my_getf2_n4(&mut a, &mut ipiv)
            } else {
                my_getf2_n5(&mut a, &mut ipiv)
            }
            .map_err(|e| format!("{ctx}: {e:?}"))?;
            if info != r.status {
                return Err(format!(
                    "{ctx}: info got {info} != want {}",
                    r.status
                ));
            }
            check_i32_slice(&ctx, &ipiv, &r.out_ints)?;
            check_u64_slice(&ctx, &a, &want_bits)
        }
        "inc:my_getrs1_n4" | "inc:my_getrs1_n5" => {
            let m = if r.routine == "inc:my_getrs1_n4" {
                4
            } else {
                5
            };
            let a = &in_v[..m * m];
            let mut b = in_v[m * m..].to_vec();
            let ipiv: Vec<i32> = r.in_ints.iter().map(|&v| v as i32).collect();
            if m == 4 {
                my_getrs1_n4(a, &ipiv, &mut b)
            } else {
                my_getrs1_n5(a, &ipiv, &mut b)
            }
            .map_err(|e| format!("{ctx}: {e:?}"))?;
            check_u64_slice(&ctx, &b, &want_bits)
        }
        "inc:my_getf2_no_pivot" => {
            let (m, lda) = (p[0], p[1]);
            let mut a = in_v;
            let info = my_getf2_no_pivot(m, &mut a, lda)
                .map_err(|e| format!("{ctx}: {e:?}"))?;
            if info != r.status {
                return Err(format!(
                    "{ctx}: info got {info} != want {}",
                    r.status
                ));
            }
            check_u64_slice(&ctx, &a, &want_bits)
        }
        "inc:my_getrs_no_pivot" => {
            let (n, nrhs, lda, ldb) = (p[0], p[1], p[2], p[3]);
            let a = &in_v[..lda * n];
            let mut b = in_v[lda * n..].to_vec();
            my_getrs_no_pivot(n, nrhs, a, lda, &mut b, ldb)
                .map_err(|e| format!("{ctx}: {e:?}"))?;
            check_u64_slice(&ctx, &b, &want_bits)
        }
        "inc:my_getrs1_no_pivot" => {
            let (n, lda, ldb) = (p[0], p[1], p[2]);
            let a = &in_v[..lda * n];
            let mut b = in_v[lda * n..].to_vec();
            my_getrs1_no_pivot(n, a, lda, &mut b, ldb)
                .map_err(|e| format!("{ctx}: {e:?}"))?;
            check_u64_slice(&ctx, &b, &want_bits)
        }
        "inc:my_laswp" => {
            let (n, lda, k1, k2) = (p[0], p[1], p[2], p[3]);
            let incx = r.params[4];
            let ipiv: Vec<i32> = r.in_ints.iter().map(|&v| v as i32).collect();
            let mut a = in_v;
            spyres_mtx::mtx_solve_unwired::my_laswp(
                n, &mut a, lda, k1, k2, &ipiv, incx,
            )
            .map_err(|e| format!("{ctx}: {e:?}"))?;
            check_u64_slice(&ctx, &a, &want_bits)
        }
        "inc:qrdcmp" => {
            let n = p[0];
            let mut a = in_v;
            let mut c = vec![0.0_f64; n];
            let mut d = vec![0.0_f64; n];
            let sing = qrdcmp(&mut a, n, &mut c, &mut d)
                .map_err(|e| format!("{ctx}: {e:?}"))?;
            if i32::from(sing) != r.status {
                return Err(format!(
                    "{ctx}: sing got {sing} != want {}",
                    r.status
                ));
            }
            let mut out = a;
            out.extend(c);
            out.extend(d);
            check_u64_slice(&ctx, &out, &want_bits)
        }
        "inc:qrsolv" => {
            let n = p[0];
            let nn = n * n;
            let a = &in_v[..nn];
            let c = &in_v[nn..nn + n];
            let d = &in_v[nn + n..nn + 2 * n];
            let mut b = in_v[nn + 2 * n..].to_vec();
            qrsolv(a, n, c, d, &mut b).map_err(|e| format!("{ctx}: {e:?}"))?;
            check_u64_slice(&ctx, &b, &want_bits)
        }
        _ => unreachable!(),
    }
}

fn check_bcyclic_decsol(r: &Row) -> Result<(), String> {
    let ctx = format!("{}::{}", r.routine, r.case_id);
    let in_v = f64s(&parse_u64s(&r.in_hex));
    let want_bits = parse_u64s(&r.out_hex);
    let p: Vec<usize> = r.params.iter().map(|&v| v as usize).collect();

    match r.routine.as_str() {
        "bcyclic_dble_work_sizes" => {
            let (lrd, lid) = bcyclic_dble_work_sizes(p[0] as i32, p[1] as i32);
            check_i32_slice(&ctx, &[lrd, lid], &r.out_ints)
        }
        "lapack_work_sizes" => {
            let (lrd, lid) = lapack_work_sizes(p[0] as i32);
            check_i32_slice(&ctx, &[lrd, lid], &r.out_ints)
        }
        "lapack_zwork_sizes" => {
            let (lcd, lrd, lid) =
                lapack_zwork_sizes(p[0] as i32, p[1] as i32, p[2] as i32);
            check_i32_slice(&ctx, &[lcd, lrd, lid], &r.out_ints)
        }
        "tridiag_work_sizes" => {
            let (lrd, lid) = tridiag_work_sizes(p[0] as i32);
            check_i32_slice(&ctx, &[lrd, lid], &r.out_ints)
        }
        "tridiag_zwork_sizes" => {
            let (lcd, lrd, lid) = tridiag_zwork_sizes(p[0] as i32);
            check_i32_slice(&ctx, &[lcd, lrd, lid], &r.out_ints)
        }
        "lapack_decsol" => {
            let (n, ndim, ml, mu) = (p[0], p[1], p[2], p[3]);
            let an = ndim * n;
            let mut a = in_v[..an].to_vec();
            let mut b = in_v[an..].to_vec();
            let mut ip = vec![0_usize; n];
            let i0 = lapack_decsol(0, n, ndim, &mut a, ml, mu, &mut b, &mut ip)
                .map_err(|e| format!("{ctx}: {e:?}"))?;
            let i1 = lapack_decsol(1, n, ndim, &mut a, ml, mu, &mut b, &mut ip)
                .map_err(|e| format!("{ctx}: {e:?}"))?;
            let _ = lapack_decsol(2, n, ndim, &mut a, ml, mu, &mut b, &mut ip);
            assert_eq!(i0, 0);
            assert_eq!(i1, r.status);
            check_usize_slice(&ctx, &ip, &r.out_ints)?;
            let mut out = a;
            out.extend(b);
            check_u64_slice(&ctx, &out, &want_bits)
        }
        "lapack_decc" | "lapack_decbc" => {
            let is_band = r.routine == "lapack_decbc";
            let (n, ndim, ml, mu, lcd) = if is_band {
                (p[0], p[1], p[2], p[3], p[4])
            } else {
                (p[0], p[1], p[0], p[0], p[2])
            };
            let an = ndim * n;
            let mut ar = in_v[..an].to_vec();
            let mut ai = in_v[an..].to_vec();
            let mut ip = vec![0_usize; n];
            let mut cpar = vec![Cplx::new(0.0, 0.0); lcd];
            let ier = if is_band {
                lapack_decbc(
                    n, ndim, &mut ar, &mut ai, ml, mu, &mut ip, lcd, &mut cpar,
                )
            } else {
                lapack_decc(n, ndim, &mut ar, &mut ai, &mut ip, lcd, &mut cpar)
            }
            .map_err(|e| format!("{ctx}: {e:?}"))?;
            assert_eq!(ier, r.status, "{ctx} ier");
            check_usize_slice(&ctx, &ip, &r.out_ints)?;
            let mut out = ar;
            out.extend(ai);
            check_u64_slice(&ctx, &out, &want_bits)
        }
        "lapack_solc" | "lapack_solbc" => {
            let is_band = r.routine == "lapack_solbc";
            let (n, ndim, ml, mu, lcd) = if is_band {
                (p[0], p[1], p[2], p[3], p[4])
            } else {
                (p[0], p[1], p[0], p[0], p[2])
            };
            let an = ndim * n;
            let ar = &in_v[..an];
            let ai = &in_v[an..2 * an];
            let mut br = in_v[2 * an..2 * an + n].to_vec();
            let mut bi = in_v[2 * an + n..].to_vec();
            let ip: Vec<usize> =
                r.in_ints.iter().map(|&v| v as usize).collect();
            let mut cpar = vec![Cplx::new(0.0, 0.0); lcd];
            let ier = if is_band {
                lapack_solbc(
                    n, ndim, ar, ai, ml, mu, &mut br, &mut bi, &ip, lcd,
                    &mut cpar,
                )
            } else {
                lapack_solc(
                    n, ndim, ar, ai, &mut br, &mut bi, &ip, lcd, &mut cpar,
                )
            }
            .map_err(|e| format!("{ctx}: {e:?}"))?;
            assert_eq!(ier, r.status, "{ctx} ier");
            let mut out = br;
            out.extend(bi);
            check_u64_slice(&ctx, &out, &want_bits)
        }
        "lapack_decsolc" => {
            let (n, ndim, ml, mu, lcd) = (p[0], p[1], p[2], p[3], p[4]);
            let an = ndim * n;
            let mut ar = in_v[..an].to_vec();
            let mut ai = in_v[an..2 * an].to_vec();
            let mut br = in_v[2 * an..2 * an + n].to_vec();
            let mut bi = in_v[2 * an + n..].to_vec();
            let mut ip = vec![0_usize; n];
            let mut cpar = vec![Cplx::new(0.0, 0.0); lcd];
            let i0 = lapack_decsolc(
                0, n, ndim, &mut ar, &mut ai, ml, mu, &mut br, &mut bi,
                &mut ip, lcd, &mut cpar,
            )
            .map_err(|e| format!("{ctx}: {e:?}"))?;
            let i1 = lapack_decsolc(
                1, n, ndim, &mut ar, &mut ai, ml, mu, &mut br, &mut bi,
                &mut ip, lcd, &mut cpar,
            )
            .map_err(|e| format!("{ctx}: {e:?}"))?;
            let _ = lapack_decsolc(
                2, n, ndim, &mut ar, &mut ai, ml, mu, &mut br, &mut bi,
                &mut ip, lcd, &mut cpar,
            );
            assert_eq!(i0, 0);
            assert_eq!(i1, r.status);
            check_usize_slice(&ctx, &ip, &r.out_ints)?;
            let mut out = ar;
            out.extend(ai);
            out.extend(br);
            out.extend(bi);
            check_u64_slice(&ctx, &out, &want_bits)
        }
        "copy_one_to_3point_jacobian" => {
            let (nvar, nz, ld_a, idiag, eqn, ne) =
                (p[0], p[1], p[2], p[3], p[4], p[5]);
            let blk = nvar * nvar * ne;
            let mut a = vec![0.0_f64; ld_a * nvar * nz];
            copy_one_to_3point_jacobian(
                nvar,
                nz,
                ld_a,
                &mut a,
                idiag,
                eqn,
                ne,
                &in_v[..blk],
                &in_v[blk..2 * blk],
                &in_v[2 * blk..],
            )
            .map_err(|e| format!("{ctx}: {e:?}"))?;
            check_u64_slice(&ctx, &a, &want_bits)
        }
        "copy_all_to_3point_jacobian" => {
            let (nvar, nz, ld_a, idiag, ne) = (p[0], p[1], p[2], p[3], p[4]);
            let blk = nvar * nvar * ne;
            let mut a = vec![0.0_f64; ld_a * nvar * nz];
            copy_all_to_3point_jacobian(
                nvar,
                nz,
                ld_a,
                &mut a,
                idiag,
                ne,
                &in_v[..blk],
                &in_v[blk..2 * blk],
                &in_v[2 * blk..],
            )
            .map_err(|e| format!("{ctx}: {e:?}"))?;
            check_u64_slice(&ctx, &a, &want_bits)
        }
        "bcyclic_solve" | "bcyclic_dble_decsolblk" => {
            let (nvar, nz) = (p[0], p[1]);
            let blk_tot = nvar * nvar * nz;
            let rhs_in = &in_v[3 * blk_tot..];
            // Faithful transcription on upstream's column-major layout.
            let mut l = in_v[..blk_tot].to_vec();
            let mut d = in_v[blk_tot..2 * blk_tot].to_vec();
            let mut u = in_v[2 * blk_tot..3 * blk_tot].to_vec();
            let mut x = rhs_in.to_vec();
            let mut ipiv = vec![0_i32; nvar * nz];
            let mut storage = OddStorage::new();
            for iop in [0, 1, 2] {
                let ierr = bcyclic_dble_decsolblk(
                    iop,
                    &mut storage,
                    nvar,
                    nz,
                    &mut l,
                    &mut d,
                    &mut u,
                    &mut x,
                    &mut ipiv,
                )
                .map_err(|e| format!("{ctx}: {e:?}"))?;
                if iop == 1 && ierr != r.status {
                    return Err(format!("{ctx}: ierr {ierr} != {}", r.status));
                }
            }
            check_u64_slice(&ctx, &x, &want_bits)?;
            if r.routine == "bcyclic_solve" {
                check_i32_slice(&ctx, &ipiv, &r.in_ints)?;
            }
            if r.routine == "bcyclic_solve" && r.case_id.starts_with("bcy_") {
                // Legacy owned-factorization helper on the same rows.
                let l_rm = cm_blocks_to_rm(nvar, nz, &in_v[..blk_tot]);
                let d_rm =
                    cm_blocks_to_rm(nvar, nz, &in_v[blk_tot..2 * blk_tot]);
                let u_rm =
                    cm_blocks_to_rm(nvar, nz, &in_v[2 * blk_tot..3 * blk_tot]);
                let fact = bcyclic_factor(nvar, nz, &l_rm, &d_rm, &u_rm, false)
                    .map_err(|e| format!("{ctx}: {e:?}"))?;
                let mut x1 = rhs_in.to_vec();
                bcyclic_solve(&fact, &mut x1, false)
                    .map_err(|e| format!("{ctx}: {e:?}"))?;
                let x2 = solve_block_tridiag_bcyclic(
                    nvar, nz, &l_rm, &d_rm, &u_rm, rhs_in, false,
                )
                .map_err(|e| format!("{ctx}: {e:?}"))?;
                check_u64_slice(&ctx, &x1, &want_bits)?;
                check_u64_slice(&ctx, &x2, &want_bits)?;
            }
            Ok(())
        }
        "bcyclic_factor" => {
            let (nvar, nz) = (p[0], p[1]);
            let sparse = p[2] != 0;
            let blk_tot = nvar * nvar * nz;
            let mut l = in_v[..blk_tot].to_vec();
            let mut d = in_v[blk_tot..2 * blk_tot].to_vec();
            let mut u = in_v[2 * blk_tot..3 * blk_tot].to_vec();
            let mut ipiv = vec![0_i32; nvar * nz];
            let mut storage = OddStorage::new();
            let ierr = mesa_bcyclic_factor(
                &mut storage,
                &mut l,
                &mut d,
                &mut u,
                &mut ipiv,
                nvar,
                nz,
                sparse,
            )
            .map_err(|e| format!("{ctx}: {e:?}"))?;
            if ierr != r.status {
                return Err(format!("{ctx}: ierr {ierr} != {}", r.status));
            }
            check_i32_slice(&ctx, &ipiv, &r.in_ints)?;
            let mut all = l;
            all.extend(d);
            all.extend(u);
            check_u64_slice(&ctx, &all, &want_bits)?;
            Ok(())
        }
        _ => unreachable!(),
    }
}

fn is_band_dense_ops_routine(name: &str) -> bool {
    matches!(
        name,
        "do_dense_to_band"
            | "dense_to_band"
            | "do_band_to_dense"
            | "band_to_dense"
            | "do_band_to_column_sparse"
            | "band_to_column_sparse"
            | "band_to_col_sparse_with_diag"
            | "do_band_to_row_sparse"
            | "band_to_row_sparse"
            | "band_to_row_sparse_with_diag"
            | "do_chunk_band_to_row_sparse"
            | "do_multiply_xa"
            | "multiply_xa"
            | "do_multiply_xa_plus_c"
            | "do_LU_factored_square_mv"
            | "do_LU_factored_square_mm"
            | "do_clip_block"
            | "do_clip_blocks"
    )
}

fn is_sparse_find_routine(name: &str) -> bool {
    matches!(
        name,
        "do_dense_to_col_sparse_0_based"
            | "dense_to_col_0_based"
            | "dense_to_col_with_diag_0_based"
            | "do_dense_to_col_sparse_0_based_qp"
            | "dense_to_col_with_diag_0_based_qp"
            | "do_dense_to_column_sparse"
            | "dense_to_col_sparse_with_diag"
            | "do_dense_to_row_sparse"
            | "dense_to_row_sparse"
            | "dense_to_row_sparse_with_diag"
            | "do_dense_to_row_sparse_0_based"
            | "dense_to_row_0_based"
            | "dense_to_row_with_diag_0_based"
            | "dense_to_sparse_with_diag"
            | "do_column_sparse_to_dense"
            | "column_sparse_to_dense"
            | "do_col_sparse_0_based_to_dense"
            | "col_sparse_0_based_to_dense"
            | "do_row_sparse_to_dense"
            | "do_column_sparse_to_band"
            | "column_sparse_to_band"
            | "do_row_sparse_to_band"
            | "find_loc_in_column_sparse"
            | "find_loc_in_column_0_based"
            | "find_loc_in_row_sparse"
            | "find_loc_in_row_0_based"
            | "find_loc_in_sparse"
    )
}

fn is_precond_dgbsvx_routine(name: &str) -> bool {
    matches!(
        name,
        "compute_band_preconditioner"
            | "compute_block_preconditioner"
            | "compute_block_left_preconditioner"
            | "DGBSVX_banded_wrapper"
            | "DGBSVX_banded_pc"
            | "DGBSVX_banded"
            | "DGBSVX_tridiagonal_wrapper"
            | "DGBSVX_block_tridiagonal"
            | "DGBSVX_block_tridiagonal_pc"
            | "DGBSVX_block_tridiagonal_padded"
    )
}

fn is_block_io_opts_routine(name: &str) -> bool {
    matches!(
        name,
        "do_block_dble_mv"
            | "block_dble_mv"
            | "do_LU_factored_block_dble_mv"
            | "do_block_multiply_xa"
            | "block_multiply_xa"
            | "write_hbcode1"
            | "mtx_write_hbcode1"
            | "read_hbcode1"
            | "write1_sparse_block"
            | "read1_sparse_block"
            | "write_block_tridiagonal"
            | "mtx_write_block_tridiagonal"
            | "read_block_tridiagonal"
            | "mtx_read_block_tridiagonal"
            | "decsol_option"
            | "decsol_option_str"
            | "is_block_tridiagonal_decsol"
    )
}

fn is_my_lapack95_routine(name: &str) -> bool {
    matches!(
        name,
        "my_gemm0"
            | "my_laswp"
            | "my_laswp_4_by_1"
            | "my_laswp_4_by_4"
            | "my_laswp_5_by_1"
            | "my_laswp_5_by_5"
            | "my_getf2_4_by_4"
            | "my_getf2_5_by_5"
            | "my_getrs_4_by_1"
            | "my_getrs_4_by_4"
            | "my_getrs_5_by_1"
            | "my_getrs_5_by_5"
    )
}

fn is_solve_inc_routine(name: &str) -> bool {
    matches!(
        name,
        "inc:my_getf2_n4"
            | "inc:my_getf2_n5"
            | "inc:my_getf2_no_pivot"
            | "inc:my_laswp"
            | "inc:my_getrs1_n4"
            | "inc:my_getrs1_n5"
            | "inc:my_getrs_no_pivot"
            | "inc:my_getrs1_no_pivot"
            | "inc:qrdcmp"
            | "inc:qrsolv"
    )
}

fn is_bcyclic_decsol_routine(name: &str) -> bool {
    matches!(
        name,
        "bcyclic_dble_work_sizes"
            | "bcyclic_factor"
            | "bcyclic_dble_decsolblk"
            | "bcyclic_solve"
            | "lapack_work_sizes"
            | "lapack_zwork_sizes"
            | "tridiag_work_sizes"
            | "tridiag_zwork_sizes"
            | "lapack_decsol"
            | "lapack_decc"
            | "lapack_decbc"
            | "lapack_solc"
            | "lapack_solbc"
            | "lapack_decsolc"
            | "copy_one_to_3point_jacobian"
            | "copy_all_to_3point_jacobian"
    )
}

fn rows_matching(pred: fn(&str) -> bool) -> Vec<Row> {
    let matched: Vec<Row> = parse_rows()
        .into_iter()
        .filter(|r| pred(&r.routine))
        .collect();
    assert!(
        !matched.is_empty(),
        "expected at least one TSV row for family"
    );
    matched
}

#[test]
fn band_and_dense_ops_match_mesa_26_4_1_bit_for_bit() {
    for row in rows_matching(is_band_dense_ops_routine) {
        check_band_dense_ops(&row).unwrap_or_else(|msg| panic!("{msg}"));
    }
}

#[test]
fn sparse_and_find_loc_match_mesa_26_4_1_bit_for_bit() {
    for row in rows_matching(is_sparse_find_routine) {
        check_sparse_find(&row).unwrap_or_else(|msg| panic!("{msg}"));
    }
}

#[test]
fn precond_and_dgbsvx_match_mesa_26_4_1_bit_for_bit() {
    crate::enter_dump_dir();
    for row in rows_matching(is_precond_dgbsvx_routine) {
        check_precond_dgbsvx_rcond(&row).unwrap_or_else(|msg| panic!("{msg}"));
    }
}

#[test]
fn block_mv_hb_io_and_decsol_options_match_mesa_26_4_1_bit_for_bit() {
    for row in rows_matching(is_block_io_opts_routine) {
        check_block_io_opts(&row).unwrap_or_else(|msg| panic!("{msg}"));
    }
}

#[test]
fn my_lapack95_unwired_matches_mesa_26_4_1_bit_for_bit() {
    for row in rows_matching(is_my_lapack95_routine) {
        check_my_lapack95(&row).unwrap_or_else(|msg| panic!("{msg}"));
    }
}

#[test]
fn mtx_solve_inc_unwired_matches_mesa_26_4_1_bit_for_bit() {
    for row in rows_matching(is_solve_inc_routine) {
        check_solve_inc(&row).unwrap_or_else(|msg| panic!("{msg}"));
    }
}

#[test]
fn bcyclic_and_decsol_unwired_match_mesa_26_4_1_bit_for_bit() {
    for row in rows_matching(is_bcyclic_decsol_routine) {
        check_bcyclic_decsol(&row).unwrap_or_else(|msg| panic!("{msg}"));
    }
}

#[test]
fn all_mtx_r2_oracle_tsv_rows_are_consumed() {
    crate::enter_dump_dir();
    let rows = parse_rows();
    assert_eq!(rows.len(), 573, "unexpected TSV row count");
    for r in &rows {
        let name = r.routine.as_str();
        let covered = is_band_dense_ops_routine(name)
            || is_sparse_find_routine(name)
            || is_precond_dgbsvx_routine(name)
            || is_block_io_opts_routine(name)
            || is_my_lapack95_routine(name)
            || is_solve_inc_routine(name)
            || is_bcyclic_decsol_routine(name)
            || is_p5_routine(name);
        assert!(covered, "unconsumed TSV routine: {name}");
    }
}

fn is_p5_routine(name: &str) -> bool {
    matches!(
        name,
        "my_gemm"
            | "my_gemm_p1"
            | "my_gemm0_p1"
            | "my_gemm_plus_mm"
            | "inc:my_gemm"
            | "inc:my_gemm_p1"
            | "inc:my_gemm0_p1"
            | "inc:my_gemm_plus_mm"
            | "my_gemv"
            | "my_gemv_p1"
            | "my_gemv_mv"
            | "my_gemv_p_mv"
            | "inc:my_gemv"
            | "inc:my_gemv_p1"
            | "inc:my_gemv_mv"
            | "inc:my_gemv_p_mv"
            | "my_getf2"
            | "my_getf2_95"
            | "my_getrs"
            | "my_getrs_95"
            | "inc:my_getf2"
            | "inc:my_getrs"
            | "inc:my_getrs1"
            | "mtx_rcond"
            | "mtx_rcond_banded"
    )
}

fn check_p5(r: &Row) -> Result<(), String> {
    let ctx = format!("{}::{}", r.routine, r.case_id);
    let in_v = f64s(&parse_u64s(&r.in_hex));
    let want_bits = parse_u64s(&r.out_hex);
    let p: Vec<usize> = r.params.iter().map(|&v| v as usize).collect();
    let ints =
        |v: &[isize]| -> Vec<i32> { v.iter().map(|&x| x as i32).collect() };
    let e = |err: spyres_mtx::MtxError| format!("{ctx}: {err:?}");
    let name = r.routine.as_str();
    if name.contains("gemm") {
        let (m, n, k, lda, ldb, ldc, ldd, lde) =
            (p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]);
        let (na, nb, nc, nd) = (lda * k, ldb * n, ldc * n, ldd * k);
        let a = &in_v[..na];
        let b = &in_v[na..na + nb];
        let mut c = in_v[na + nb..na + nb + nc].to_vec();
        let d = &in_v[na + nb + nc..na + nb + nc + nd];
        let ee = &in_v[na + nb + nc + nd..];
        match name.trim_start_matches("inc:") {
            "my_gemm" => l95::my_gemm(m, n, k, a, lda, b, ldb, &mut c, ldc),
            "my_gemm_p1" => {
                l95::my_gemm_p1(m, n, k, a, lda, b, ldb, &mut c, ldc)
            }
            "my_gemm0_p1" => {
                l95::my_gemm0_p1(m, n, k, a, lda, b, ldb, &mut c, ldc)
            }
            _ => l95::my_gemm_plus_mm(
                m, n, k, a, lda, b, ldb, d, ldd, ee, lde, &mut c, ldc,
            ),
        }
        .map_err(e)?;
        return check_u64_slice(&ctx, &c, &want_bits);
    }
    if name.contains("gemv") {
        let (m, k, lda, ldd) = (p[0], p[1], p[2], p[3]);
        let (na, nd) = (lda * k, ldd * k);
        let a = &in_v[..na];
        let d = &in_v[na..na + nd];
        let x = &in_v[na + nd..na + nd + k];
        let z = &in_v[na + nd + k..na + nd + 2 * k];
        let mut y = in_v[na + nd + 2 * k..].to_vec();
        match name.trim_start_matches("inc:") {
            "my_gemv" => l95::my_gemv(m, k, a, lda, x, &mut y),
            "my_gemv_p1" => l95::my_gemv_p1(m, k, a, lda, x, &mut y),
            "my_gemv_mv" => l95::my_gemv_mv(m, k, a, lda, x, d, ldd, z, &mut y),
            _ => l95::my_gemv_p_mv(m, k, a, lda, x, d, ldd, z, &mut y),
        }
        .map_err(e)?;
        return check_u64_slice(&ctx, &y, &want_bits);
    }
    match name {
        "my_getf2" | "my_getf2_95" => {
            let (m, lda) = (p[0], p[1]);
            let sfmin = in_v[0];
            let mut a = in_v[1..].to_vec();
            let mut ipiv = vec![0_i32; m];
            let mut info = -99_i32;
            if name == "my_getf2" {
                l95::my_getf2(m, &mut a, lda, &mut ipiv, sfmin, &mut info)
            } else {
                l95::my_getf2_95(m, &mut a, lda, &mut ipiv, sfmin, &mut info)
            }
            .map_err(e)?;
            if info != r.status {
                return Err(format!("{ctx}: info {info} != {}", r.status));
            }
            check_i32_slice(&ctx, &ipiv, &r.out_ints)?;
            check_u64_slice(&ctx, &a, &want_bits)
        }
        "inc:my_getf2" => {
            let (m, lda) = (p[0], p[1]);
            let mut a = in_v.clone();
            let mut ipiv = vec![0_i32; m];
            let mut info = -99_i32;
            inc::my_getf2(m, &mut a, lda, &mut ipiv, &mut info).map_err(e)?;
            if info != r.status {
                return Err(format!("{ctx}: info {info} != {}", r.status));
            }
            check_i32_slice(&ctx, &ipiv, &r.out_ints)?;
            check_u64_slice(&ctx, &a, &want_bits)
        }
        "my_getrs" | "my_getrs_95" | "inc:my_getrs" => {
            let (n, nrhs, lda, ldb) = (p[0], p[1], p[2], p[3]);
            let ipiv = ints(&r.in_ints);
            let a = &in_v[..lda * n];
            let mut b = in_v[lda * n..].to_vec();
            let info = match name {
                "my_getrs" => {
                    l95::my_getrs(n, nrhs, a, lda, &ipiv, &mut b, ldb)
                }
                "my_getrs_95" => {
                    l95::my_getrs_95(n, nrhs, a, lda, &ipiv, &mut b, ldb)
                }
                _ => inc::my_getrs(n, nrhs, a, lda, &ipiv, &mut b, ldb),
            }
            .map_err(e)?;
            if info != r.status {
                return Err(format!("{ctx}: info {info} != {}", r.status));
            }
            check_u64_slice(&ctx, &b, &want_bits)
        }
        "inc:my_getrs1" => {
            let (n, lda) = (p[0], p[1]);
            let ipiv = ints(&r.in_ints);
            let a = &in_v[..lda * n];
            let mut b = in_v[lda * n..].to_vec();
            let info = inc::my_getrs1(n, a, lda, &ipiv, &mut b).map_err(e)?;
            if info != r.status {
                return Err(format!("{ctx}: info {info} != {}", r.status));
            }
            check_u64_slice(&ctx, &b, &want_bits)
        }
        "mtx_rcond" => {
            let (n, lda, notran) = (p[0], p[1], p[2]);
            let mut a = in_v.clone();
            let mut ipiv = vec![0usize; n];
            let mut rcond = -1.0_f64;
            let tr = if notran == 1 { "N" } else { "T" };
            let info = mtx_rcond(tr, n, lda, &mut a, &mut ipiv, &mut rcond)
                .map_err(e)?;
            if info != r.status {
                return Err(format!("{ctx}: info {info} != {}", r.status));
            }
            let piv: Vec<usize> = ipiv;
            check_usize_slice(&ctx, &piv, &r.out_ints)?;
            // On info /= 0 upstream returns before assigning the intent(out)
            // rcond (mtx_rcond.dek:25), so its value is undefined (the
            // driver's stale variable); only the factors are compared.
            if info != 0 {
                return check_u64_slice(&ctx, &a, &want_bits[1..]);
            }
            let mut got = vec![rcond];
            got.extend(a);
            check_u64_slice(&ctx, &got, &want_bits)
        }
        "mtx_rcond_banded" => {
            let (m, n, ku, kl, ldab, notran) =
                (p[0], p[1], p[2], p[3], p[4], p[5]);
            let mut ab = in_v.clone();
            let mut ipiv = vec![0usize; n];
            let mut rcond = -1.0_f64;
            let tr = if notran == 1 { "n" } else { "t" };
            let info = mtx_rcond_banded(
                tr, m, n, ku, kl, &mut ab, ldab, &mut ipiv, &mut rcond,
            )
            .map_err(e)?;
            if info != r.status {
                return Err(format!("{ctx}: info {info} != {}", r.status));
            }
            check_usize_slice(&ctx, &ipiv, &r.out_ints)?;
            // As for mtx_rcond: rcond is undefined on info /= 0
            // (mtx_rcond.dek:60).
            if info != 0 {
                return check_u64_slice(&ctx, &ab, &want_bits[1..]);
            }
            let mut got = vec![rcond];
            got.extend(ab);
            check_u64_slice(&ctx, &got, &want_bits)
        }
        _ => unreachable!(),
    }
}

#[test]
fn p5_general_lapack95_inc_and_rcond_match_mesa_26_4_1_bit_for_bit() {
    for row in rows_matching(is_p5_routine) {
        check_p5(&row).unwrap_or_else(|msg| panic!("{msg}"));
    }
}
