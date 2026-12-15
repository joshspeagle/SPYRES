// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit replay of the Reference BLAS/LAPACK 3.12.0 oracle for `ZGEMM`
//! (every `TRANSA`/`TRANSB` pair), `ZTRSM` (every `SIDE`/`UPLO`/`TRANSA`/
//! `DIAG`), `ZGESVX` with `FACT = 'F'`, and blocked `ZGETRF`
//! (`min(m, n) > 64`), generated from the MESA SDK `x86_64-linux-26.6.1`
//! crmath-slot liblapack/libblas
//! (`benchmarks/fortran_mesa/gyre_lapack_misc_oracles/`). Every output
//! element is compared on all 64 bits of both parts; every record is read.

#![allow(clippy::many_single_char_names)]

use spyres_gyre::fcomplex::Cplx;
use spyres_gyre::lapack::zblas::{zgemm, ztrsm};
use spyres_gyre::lapack::zgesvx::zgesvx;
use spyres_gyre::lapack::zlu::zgetrf;

const ORACLE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/gyre_lapack_misc_oracles/mesa_26_4_1_gyre_lapack_misc.hex"
));

fn reals(s: &str) -> Vec<f64> {
    s.split(' ')
        .filter(|w| !w.is_empty())
        .map(|w| f64::from_bits(u64::from_str_radix(w, 16).expect("hex")))
        .collect()
}

fn cplxs(v: &[f64]) -> Vec<Cplx> {
    v.chunks(2).map(|c| Cplx::new(c[0], c[1])).collect()
}

/// Pops the next `n` complex values from `v`.
fn take_c(v: &mut &[f64], n: usize) -> Vec<Cplx> {
    let (h, t) = v.split_at(2 * n);
    *v = t;
    cplxs(h)
}

fn take_r(v: &mut &[f64], n: usize) -> Vec<f64> {
    let (h, t) = v.split_at(n);
    *v = t;
    h.to_vec()
}

fn same_c(what: &str, got: &[Cplx], want: &[Cplx]) {
    assert_eq!(got.len(), want.len(), "{what} length");
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            g.re.to_bits() == w.re.to_bits()
                && g.im.to_bits() == w.im.to_bits(),
            "{what}[{k}]: got {g:?}, want {w:?}"
        );
    }
}

fn same_r(what: &str, got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{what} length");
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            g.to_bits() == w.to_bits(),
            "{what}[{k}]: got {g:e} ({:016X}), want {w:e} ({:016X})",
            g.to_bits(),
            w.to_bits()
        );
    }
}

fn check_zgemm(id: &str, dims: &[&str], data: &str, out: &str) {
    let (ta, tb) = (dims[0].as_bytes()[0], dims[1].as_bytes()[0]);
    let [m, n, k]: [usize; 3] =
        std::array::from_fn(|i| dims[2 + i].parse().expect("dim"));
    let (ra, ca) = if ta == b'N' { (m, k) } else { (k, m) };
    let (rb, cb) = if tb == b'N' { (k, n) } else { (n, k) };
    let (lda, ldb, ldc) = (ra.max(1), rb.max(1), m.max(1));
    let v = reals(data);
    let mut s = v.as_slice();
    let ab = take_c(&mut s, 2);
    let a = take_c(&mut s, lda * ca);
    let b = take_c(&mut s, ldb * cb);
    let mut c = take_c(&mut s, ldc * n);
    assert!(s.is_empty(), "{id}: trailing inputs");
    zgemm(ta, tb, m, n, k, ab[0], &a, lda, &b, ldb, ab[1], &mut c, ldc)
        .unwrap_or_else(|e| panic!("{id}: {e:?}"));
    same_c(&format!("ZGEMM {id} C"), &c, &cplxs(&reals(out)));
}

fn check_ztrsm(id: &str, dims: &[&str], data: &str, out: &str) {
    let f: Vec<u8> = dims[..4].iter().map(|d| d.as_bytes()[0]).collect();
    let (m, n): (usize, usize) =
        (dims[4].parse().expect("m"), dims[5].parse().expect("n"));
    let na = if f[0] == b'L' { m } else { n };
    let v = reals(data);
    let mut s = v.as_slice();
    let alpha = take_c(&mut s, 1)[0];
    let a = take_c(&mut s, na * na);
    let mut b = take_c(&mut s, m * n);
    assert!(s.is_empty(), "{id}: trailing inputs");
    ztrsm(
        f[0],
        f[1],
        f[2],
        f[3],
        m,
        n,
        alpha,
        &a,
        na,
        &mut b,
        m.max(1),
    )
    .unwrap_or_else(|e| panic!("{id}: {e:?}"));
    same_c(&format!("ZTRSM {id} B"), &b, &cplxs(&reals(out)));
}

fn check_zgesvx_f(id: &str, dims: &[&str], cols: &[&str]) {
    let trans = dims[0].as_bytes()[0];
    let (n, nrhs): (usize, usize) =
        (dims[1].parse().expect("n"), dims[2].parse().expect("nrhs"));
    let mut equed = dims[3].as_bytes()[0];
    let v = reals(cols[0]);
    let mut s = v.as_slice();
    let mut a = take_c(&mut s, n * n);
    let mut b = take_c(&mut s, n * nrhs);
    let mut af = take_c(&mut s, n * n);
    let mut r = take_r(&mut s, n);
    let mut c = take_r(&mut s, n);
    assert!(s.is_empty(), "{id}: trailing inputs");
    let mut ipiv: Vec<usize> = cols[1]
        .split(' ')
        .map(|w| w.parse().expect("ipiv"))
        .collect();
    let o = reals(cols[2]);
    let mut s = o.as_slice();
    let want_a = take_c(&mut s, n * n);
    let want_b = take_c(&mut s, n * nrhs);
    let want_x = take_c(&mut s, n * nrhs);
    let want_tail = take_r(&mut s, 2 + 2 * nrhs);
    let ints: Vec<i64> = cols[3]
        .split(' ')
        .map(|w| w.parse().expect("int"))
        .collect();
    let mut x = vec![Cplx::new(0.0, 0.0); n * nrhs];
    let got = zgesvx(
        b'F', trans, n, nrhs, &mut a, &mut af, &mut ipiv, &mut equed, &mut r,
        &mut c, &mut b, &mut x,
    )
    .unwrap_or_else(|e| panic!("{id}: {e:?}"));
    assert_eq!(i64::from(equed), ints[0], "ZGESVXF {id} equed");
    assert_eq!(
        i64::try_from(got.info).ok(),
        Some(ints[1]),
        "ZGESVXF {id} info"
    );
    same_c(&format!("ZGESVXF {id} A"), &a, &want_a);
    same_c(&format!("ZGESVXF {id} B"), &b, &want_b);
    same_r(
        &format!("ZGESVXF {id} rcond rpvgrw"),
        &[got.rcond, got.rpvgrw],
        &want_tail[..2],
    );
    if got.info == 0 || got.info == n + 1 {
        same_c(&format!("ZGESVXF {id} X"), &x, &want_x);
        same_r(
            &format!("ZGESVXF {id} ferr"),
            &got.ferr,
            &want_tail[2..2 + nrhs],
        );
        same_r(
            &format!("ZGESVXF {id} berr"),
            &got.berr,
            &want_tail[2 + nrhs..],
        );
    }
}

fn check_zgetrf(id: &str, dims: &[&str], cols: &[&str]) {
    let [m, n, lda]: [usize; 3] =
        std::array::from_fn(|i| dims[i].parse().expect("dim"));
    let mut a = cplxs(&reals(cols[0]));
    assert_eq!(a.len(), lda * n, "ZGETRF {id} A_in len");
    let want_a = cplxs(&reals(cols[1]));
    let ints: Vec<usize> = cols[2]
        .split(' ')
        .filter(|w| !w.is_empty())
        .map(|w| w.parse().expect("int"))
        .collect();
    let mn = m.min(n);
    assert_eq!(ints.len(), 1 + mn, "ZGETRF {id} ints len");
    let want_info = ints[0];
    let want_ipiv = &ints[1..];
    let mut ipiv = vec![0usize; mn];
    let got_info = zgetrf(m, n, &mut a, lda, &mut ipiv)
        .unwrap_or_else(|e| panic!("ZGETRF {id}: {e:?}"));
    assert_eq!(got_info, want_info, "ZGETRF {id} info");
    assert_eq!(ipiv, want_ipiv, "ZGETRF {id} ipiv");
    same_c(&format!("ZGETRF {id} A"), &a, &want_a);
}

#[test]
fn zgemm_ztrsm_and_zgesvx_fact_f_match_reference_lapack_bit_for_bit() {
    let (mut n_gemm, mut n_trsm, mut n_gesvx, mut n_getrf) = (0, 0, 0, 0);
    for line in ORACLE.lines().filter(|l| !l.starts_with('#')) {
        let cols: Vec<&str> = line.split('\t').collect();
        let dims: Vec<&str> = cols[2].split(' ').collect();
        match cols[0] {
            "ZGEMM" => {
                check_zgemm(cols[1], &dims, cols[3], cols[4]);
                n_gemm += 1;
            }
            "ZTRSM" => {
                check_ztrsm(cols[1], &dims, cols[3], cols[4]);
                n_trsm += 1;
            }
            "ZGESVXF" => {
                check_zgesvx_f(cols[1], &dims, &cols[3..]);
                n_gesvx += 1;
            }
            "ZGETRF" => {
                check_zgetrf(cols[1], &dims, &cols[3..]);
                n_getrf += 1;
            }
            other => panic!("unknown record {other}"),
        }
    }
    assert_eq!((n_gemm, n_trsm, n_gesvx, n_getrf), (126, 120, 24, 8));
}
