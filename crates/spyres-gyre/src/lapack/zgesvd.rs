// SPDX-License-Identifier: GPL-3.0-only
//! Reference LAPACK 3.12.0 `ZGESVD` (`SRC/zgesvd.f`), double precision, as
//! the MESA SDK `26.6.1` builds it (`gfortran -O2 -fPIC`): every `JOBU`/
//! `JOBVT` combination and every path (1-10 for `m >= n`, 1t-10t for
//! `m < n`), the workspace-dependent variants inside each path, the
//! workspace query and the `ZLASCL`/`DLASCL` rescaling of matrices with
//! norms outside `[SMLNUM, BIGNUM]`.
//!
//! # Transcription
//!
//! The executable body of each path (`zgesvd.f:655-3677`) is a sequence of
//! `CALL`s on views of `A`, `U`, `VT`, `WORK`, `RWORK` and `S`; it is
//! transcribed statement for statement below, with upstream's comments.
//! Upstream passes several views of the one `WORK` array to a call (`R` in
//! `WORK(IR)`, the reflector scalars in `WORK(ITAUQ)`, ...), so every
//! array argument here is a reference `(array, 0-based offset)` and the
//! wrappers on `Ctx` copy each view in, call the routine and copy the
//! written views back. LAPACK requires the views of one call not to
//! overlap, so this gives the values upstream computes. The `WORK(IWORK)`
//! and `RWORK(IRWORK)` scratch arguments are not used: each routine sizes
//! its own scratch, and the declared size `LWORK-IWORK+1` is passed on, so
//! the block sizes the callees derive from it are upstream's.
//!
//! Integer locals keep Fortran's signed `INTEGER` arithmetic (`isize`).

use super::eig::dlascl_g;
use super::zaux::{zlacpy, zlange};
use super::zblas::zgemm;
use super::zeig::{zlascl_g, zlaset};
use super::zqr::{zgelqf, zgelqf_lwkopt, zgeqrf, zunmbr};
use super::zsvd::{
    zbdsqr_tol, zgebrd, zgeqrf_lwkopt, zungbr, zungbr_lwkopt, zunglq,
    zunglq_lwkopt, zungqr, zungqr_lwkopt,
};
use super::{dlamch, ilaenv_mnthr, lsame, LapackError};
use crate::fcomplex::Cplx;

const CZERO: Cplx = Cplx::new(0.0, 0.0);
const CONE: Cplx = Cplx::new(1.0, 0.0);
/// `ILAENV(1, 'ZGEBRD', ...)` (`SRC/ilaenv.f:400-415`).
const NB32: isize = 32;

fn bad(routine: &'static str, info: i32) -> LapackError {
    LapackError::IllegalArgument { routine, info }
}

/// A complex array argument: the array and the 0-based offset of its
/// first element (`CDUM` is upstream's one-element dummy).
#[derive(Debug, Clone, Copy)]
enum Z {
    A(usize),
    U(usize),
    Vt(usize),
    W(usize),
    Cdum,
}

/// A real array argument (`S(off)` or `RWORK(off)`, 0-based).
#[derive(Debug, Clone, Copy)]
enum R {
    S(usize),
    Rw(usize),
}

/// `ix` for signed Fortran indices: offset of `X(i,j)` (1-based) with
/// leading dimension `ld`.
#[allow(clippy::cast_sign_loss)]
fn zi(i: isize, j: isize, ld: isize) -> Result<usize, LapackError> {
    let off = (i - 1) + (j - 1) * ld;
    if i < 1 || j < 1 || off < 0 {
        return Err(bad("ZGESVD", -6));
    }
    Ok(off as usize)
}

/// 0-based offset of the 1-based `WORK(e)` / `RWORK(e)`.
#[allow(clippy::cast_sign_loss)]
fn zo(e: isize) -> Result<usize, LapackError> {
    if e < 1 {
        return Err(bad("ZGESVD", -13));
    }
    Ok((e - 1) as usize)
}

/// A nonnegative Fortran `INTEGER` dimension.
#[allow(clippy::cast_sign_loss)]
fn uz(x: isize) -> Result<usize, LapackError> {
    if x < 0 {
        return Err(bad("ZGESVD", -3));
    }
    Ok(x as usize)
}

/// Entries spanned by an `m x n` matrix view with leading dimension `ld`.
fn mlen(m: usize, n: usize, ld: usize) -> usize {
    if m == 0 || n == 0 {
        0
    } else {
        ld * (n - 1) + m
    }
}

fn imax(a: isize, b: isize) -> isize {
    a.max(b)
}

fn imin(a: isize, b: isize) -> isize {
    a.min(b)
}

/// The arrays of one `ZGESVD` call and the wrappers that pass views of
/// them to the routines `ZGESVD` calls.
struct Ctx<'a> {
    a: &'a mut [Cplx],
    u: &'a mut [Cplx],
    vt: &'a mut [Cplx],
    s: &'a mut [f64],
    rwork: &'a mut [f64],
    work: Vec<Cplx>,
    tolmul: Option<f64>,
}

impl Ctx<'_> {
    fn zarr(&mut self, z: Z) -> (&mut [Cplx], usize) {
        match z {
            Z::A(o) => (&mut *self.a, o),
            Z::U(o) => (&mut *self.u, o),
            Z::Vt(o) => (&mut *self.vt, o),
            Z::W(o) => (&mut self.work[..], o),
            Z::Cdum => (&mut [], 0),
        }
    }

    fn rarr(&mut self, r: R) -> (&mut [f64], usize) {
        match r {
            R::S(o) => (&mut *self.s, o),
            R::Rw(o) => (&mut *self.rwork, o),
        }
    }

    /// Copy of the `len` entries of a complex view (`CDUM`: one zero).
    fn zget(&mut self, z: Z, len: usize) -> Result<Vec<Cplx>, LapackError> {
        if let Z::Cdum = z {
            return Ok(vec![CZERO; len.max(1)]);
        }
        if len == 0 {
            return Ok(Vec::new());
        }
        let (arr, o) = self.zarr(z);
        arr.get(o..o + len)
            .map(<[Cplx]>::to_vec)
            .ok_or_else(|| bad("ZGESVD", -13))
    }

    fn zput(&mut self, z: Z, v: &[Cplx]) {
        if let Z::Cdum = z {
            return;
        }
        let (arr, o) = self.zarr(z);
        arr[o..o + v.len()].copy_from_slice(v);
    }

    fn rget(&mut self, r: R, len: usize) -> Result<Vec<f64>, LapackError> {
        if len == 0 {
            return Ok(Vec::new());
        }
        let (arr, o) = self.rarr(r);
        arr.get(o..o + len)
            .map(<[f64]>::to_vec)
            .ok_or_else(|| bad("ZGESVD", -14))
    }

    fn rput(&mut self, r: R, v: &[f64]) {
        let (arr, o) = self.rarr(r);
        arr[o..o + v.len()].copy_from_slice(v);
    }

    /// `ZGEQRF(M, N, A, LDA, TAU, WORK, LWORK, INFO)`.
    #[allow(clippy::too_many_arguments)]
    fn zgeqrf(
        &mut self,
        m: isize,
        n: isize,
        a: Z,
        lda: isize,
        tau: Z,
        _w: Z,
        lwork: isize,
    ) -> Result<(), LapackError> {
        let (m, n, lda, lwork) = (uz(m)?, uz(n)?, uz(lda)?, uz(lwork)?);
        let mut av = self.zget(a, mlen(m, n, lda))?;
        let mut tv = self.zget(tau, m.min(n))?;
        zgeqrf(m, n, &mut av, lda, &mut tv, lwork)?;
        self.zput(a, &av);
        self.zput(tau, &tv);
        Ok(())
    }

    /// `ZGELQF(M, N, A, LDA, TAU, WORK, LWORK, INFO)`.
    #[allow(clippy::too_many_arguments)]
    fn zgelqf(
        &mut self,
        m: isize,
        n: isize,
        a: Z,
        lda: isize,
        tau: Z,
        _w: Z,
        lwork: isize,
    ) -> Result<(), LapackError> {
        let (m, n, lda, lwork) = (uz(m)?, uz(n)?, uz(lda)?, uz(lwork)?);
        let mut av = self.zget(a, mlen(m, n, lda))?;
        let mut tv = self.zget(tau, m.min(n))?;
        zgelqf(m, n, &mut av, lda, &mut tv, lwork)?;
        self.zput(a, &av);
        self.zput(tau, &tv);
        Ok(())
    }

    /// `ZUNGQR(M, N, K, A, LDA, TAU, WORK, LWORK, INFO)`.
    #[allow(clippy::too_many_arguments)]
    fn zungqr(
        &mut self,
        m: isize,
        n: isize,
        k: isize,
        a: Z,
        lda: isize,
        tau: Z,
        _w: Z,
        lwork: isize,
    ) -> Result<(), LapackError> {
        let (m, n, k, lda, lwork) =
            (uz(m)?, uz(n)?, uz(k)?, uz(lda)?, uz(lwork)?);
        let mut av = self.zget(a, mlen(m, n, lda))?;
        let tv = self.zget(tau, k)?;
        zungqr(m, n, k, &mut av, lda, &tv, lwork)?;
        self.zput(a, &av);
        Ok(())
    }

    /// `ZUNGLQ(M, N, K, A, LDA, TAU, WORK, LWORK, INFO)`.
    #[allow(clippy::too_many_arguments)]
    fn zunglq(
        &mut self,
        m: isize,
        n: isize,
        k: isize,
        a: Z,
        lda: isize,
        tau: Z,
        _w: Z,
        lwork: isize,
    ) -> Result<(), LapackError> {
        let (m, n, k, lda, lwork) =
            (uz(m)?, uz(n)?, uz(k)?, uz(lda)?, uz(lwork)?);
        let mut av = self.zget(a, mlen(m, n, lda))?;
        let tv = self.zget(tau, k)?;
        zunglq(m, n, k, &mut av, lda, &tv, lwork)?;
        self.zput(a, &av);
        Ok(())
    }

    /// `ZUNGBR(VECT, M, N, K, A, LDA, TAU, WORK, LWORK, INFO)`.
    #[allow(clippy::too_many_arguments)]
    fn zungbr(
        &mut self,
        vect: u8,
        m: isize,
        n: isize,
        k: isize,
        a: Z,
        lda: isize,
        tau: Z,
        _w: Z,
        lwork: isize,
    ) -> Result<(), LapackError> {
        let (m, n, k, lda, lwork) =
            (uz(m)?, uz(n)?, uz(k)?, uz(lda)?, uz(lwork)?);
        let ntau = if lsame(vect, b'Q') {
            m.min(k)
        } else {
            n.min(k)
        };
        let mut av = self.zget(a, mlen(m, n, lda))?;
        let tv = self.zget(tau, ntau)?;
        zungbr(vect, m, n, k, &mut av, lda, &tv, lwork)?;
        self.zput(a, &av);
        Ok(())
    }

    /// `ZGEBRD(M, N, A, LDA, D, E, TAUQ, TAUP, WORK, LWORK, INFO)`.
    #[allow(clippy::too_many_arguments)]
    fn zgebrd(
        &mut self,
        m: isize,
        n: isize,
        a: Z,
        lda: isize,
        d: R,
        e: R,
        tauq: Z,
        taup: Z,
        _w: Z,
        lwork: isize,
    ) -> Result<(), LapackError> {
        let (m, n, lda, lwork) = (uz(m)?, uz(n)?, uz(lda)?, uz(lwork)?);
        let mn = m.min(n);
        let mut av = self.zget(a, mlen(m, n, lda))?;
        let mut dv = self.rget(d, mn)?;
        let mut ev = self.rget(e, mn)?;
        let mut qv = self.zget(tauq, mn)?;
        let mut pv = self.zget(taup, mn)?;
        zgebrd(
            m, n, &mut av, lda, &mut dv, &mut ev, &mut qv, &mut pv, lwork,
        )?;
        self.zput(a, &av);
        self.rput(d, &dv);
        self.rput(e, &ev);
        self.zput(tauq, &qv);
        self.zput(taup, &pv);
        Ok(())
    }

    /// `ZBDSQR(UPLO, N, NCVT, NRU, NCC, D, E, VT, LDVT, U, LDU, C, LDC,
    /// RWORK, INFO)`; returns `INFO`. `E` is passed with `N` entries
    /// (`DLASQ1`'s `INFO = 2` branch writes `E(N)`).
    #[allow(clippy::too_many_arguments)]
    fn zbdsqr(
        &mut self,
        uplo: u8,
        n: isize,
        ncvt: isize,
        nru: isize,
        ncc: isize,
        d: R,
        e: R,
        vt: Z,
        ldvt: isize,
        u: Z,
        ldu: isize,
        _c: Z,
        _ldc: isize,
        _rw: R,
    ) -> Result<usize, LapackError> {
        let (n, ncvt, nru, ldvt, ldu) =
            (uz(n)?, uz(ncvt)?, uz(nru)?, uz(ldvt)?, uz(ldu)?);
        debug_assert_eq!(ncc, 0);
        let mut dv = self.rget(d, n)?;
        let mut ev = self.rget(e, n)?;
        let mut vv = self.zget(vt, mlen(n, ncvt, ldvt))?;
        let mut uv = self.zget(u, mlen(nru, n, ldu))?;
        let info = zbdsqr_tol(
            uplo,
            n,
            ncvt,
            nru,
            &mut dv,
            &mut ev,
            &mut vv,
            ldvt,
            &mut uv,
            ldu,
            self.tolmul,
        )?;
        self.rput(d, &dv);
        self.rput(e, &ev);
        if ncvt > 0 {
            self.zput(vt, &vv);
        }
        if nru > 0 {
            self.zput(u, &uv);
        }
        Ok(info)
    }

    /// `ZLACPY(UPLO, M, N, A, LDA, B, LDB)`.
    #[allow(clippy::too_many_arguments)]
    fn zlacpy(
        &mut self,
        uplo: u8,
        m: isize,
        n: isize,
        a: Z,
        lda: isize,
        b: Z,
        ldb: isize,
    ) -> Result<(), LapackError> {
        let (m, n, lda, ldb) = (uz(m)?, uz(n)?, uz(lda)?, uz(ldb)?);
        let av = self.zget(a, mlen(m, n, lda))?;
        let mut bv = self.zget(b, mlen(m, n, ldb))?;
        zlacpy(uplo, m, n, &av, lda, &mut bv, ldb);
        self.zput(b, &bv);
        Ok(())
    }

    /// `ZLASET(UPLO, M, N, ALPHA, BETA, A, LDA)`.
    #[allow(clippy::too_many_arguments)]
    fn zlaset(
        &mut self,
        uplo: u8,
        m: isize,
        n: isize,
        alpha: Cplx,
        beta: Cplx,
        a: Z,
        lda: isize,
    ) -> Result<(), LapackError> {
        let (m, n, lda) = (uz(m)?, uz(n)?, uz(lda)?);
        let mut av = self.zget(a, mlen(m, n, lda))?;
        zlaset(uplo, m, n, alpha, beta, &mut av, lda);
        self.zput(a, &av);
        Ok(())
    }

    /// `ZGEMM(TRANSA, TRANSB, M, N, K, ALPHA, A, LDA, B, LDB, BETA, C,
    /// LDC)`.
    #[allow(clippy::too_many_arguments)]
    fn zgemm(
        &mut self,
        ta: u8,
        tb: u8,
        m: isize,
        n: isize,
        k: isize,
        alpha: Cplx,
        a: Z,
        lda: isize,
        b: Z,
        ldb: isize,
        beta: Cplx,
        c: Z,
        ldc: isize,
    ) -> Result<(), LapackError> {
        let (m, n, k, lda, ldb, ldc) =
            (uz(m)?, uz(n)?, uz(k)?, uz(lda)?, uz(ldb)?, uz(ldc)?);
        let (ar, ac) = if lsame(ta, b'N') { (m, k) } else { (k, m) };
        let (br, bc) = if lsame(tb, b'N') { (k, n) } else { (n, k) };
        let av = self.zget(a, mlen(ar, ac, lda))?;
        let bv = self.zget(b, mlen(br, bc, ldb))?;
        let mut cv = self.zget(c, mlen(m, n, ldc))?;
        zgemm(
            ta, tb, m, n, k, alpha, &av, lda, &bv, ldb, beta, &mut cv, ldc,
        )?;
        self.zput(c, &cv);
        Ok(())
    }

    /// `ZUNMBR(VECT, SIDE, TRANS, M, N, K, A, LDA, TAU, C, LDC, WORK,
    /// LWORK, INFO)`.
    #[allow(clippy::too_many_arguments)]
    fn zunmbr(
        &mut self,
        vect: u8,
        side: u8,
        trans: u8,
        m: isize,
        n: isize,
        k: isize,
        a: Z,
        lda: isize,
        tau: Z,
        c: Z,
        ldc: isize,
        _w: Z,
        lwork: isize,
    ) -> Result<(), LapackError> {
        let (m, n, k, lda, ldc, lwork) =
            (uz(m)?, uz(n)?, uz(k)?, uz(lda)?, uz(ldc)?, uz(lwork)?);
        let nq = if lsame(side, b'L') { m } else { n };
        let (ar, ac) = if lsame(vect, b'Q') {
            (nq, k)
        } else {
            (nq.min(k), nq)
        };
        let mut av = self.zget(a, mlen(ar, ac, lda))?;
        let tv = self.zget(tau, nq.min(k))?;
        let mut cv = self.zget(c, mlen(m, n, ldc))?;
        zunmbr(
            vect, side, trans, m, n, k, &mut av, lda, &tv, &mut cv, ldc, lwork,
        )?;
        self.zput(a, &av);
        self.zput(c, &cv);
        Ok(())
    }
}

/// Output of [`zgesvd_full`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZgesvdInfo {
    /// `WORK(1)` on exit (`MAXWRK`).
    pub work1: f64,
    /// `INFO` from `ZBDSQR` (`> 0`: unconverged superdiagonals, which
    /// `RWORK(1:min(m,n)-1)` then holds).
    pub info: usize,
}

/// The workspace sizes of the `ZGESVD` query (`zgesvd.f:311-614`):
/// `(MINWRK, MAXWRK, WRKBL, MNTHR)`.
#[allow(clippy::too_many_lines, clippy::similar_names)]
fn workspace(
    jobu: u8,
    jobvt: u8,
    m: isize,
    n: isize,
) -> (isize, isize, isize, isize) {
    let wntua = lsame(jobu, b'A');
    let wntus = lsame(jobu, b'S');
    let wntuas = wntua || wntus;
    let wntuo = lsame(jobu, b'O');
    let wntun = lsame(jobu, b'N');
    let wntva = lsame(jobvt, b'A');
    let wntvs = lsame(jobvt, b'S');
    let wntvas = wntva || wntvs;
    let wntvo = lsame(jobvt, b'O');
    let wntvn = lsame(jobvt, b'N');
    let minmn = m.min(n);
    let mut minwrk: isize = 1;
    let mut maxwrk: isize = 1;
    let mut wrkbl: isize = 0;
    let mut mnthr: isize = 0;
    #[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
    let ub = |x: isize| x as usize;
    #[allow(clippy::cast_possible_wrap)]
    let ib = |x: usize| x as isize;
    // Workspace queries of the callees (`INT(CDUM(1))`)
    let geqrf = |m: isize, n: isize| ib(zgeqrf_lwkopt(ub(m), ub(n)));
    let gelqf = |m: isize| ib(zgelqf_lwkopt(ub(m)));
    let ungqr = |n: isize| ib(zungqr_lwkopt(ub(n)));
    let unglq = |m: isize| ib(zunglq_lwkopt(ub(m)));
    let gebrd = |m: isize, n: isize| (m + n) * NB32;
    let ungbr = |v: u8, m: isize, n: isize, k: isize| {
        ib(zungbr_lwkopt(v, ub(m), ub(n), ub(k)))
    };
    if m >= n && minmn > 0 {
        // Space needed for ZBDSQR is BDSPAC = 5*N (zgesvd.f:315-338)
        mnthr = ib(ilaenv_mnthr(ub(m), ub(n)));
        let lwork_zgeqrf = geqrf(m, n);
        let lwork_zungqr_n = ungqr(n);
        let lwork_zungqr_m = ungqr(m);
        let mut lwork_zgebrd = gebrd(n, n);
        let lwork_zungbr_p = ungbr(b'P', n, n, n);
        let mut lwork_zungbr_q = ungbr(b'Q', n, n, n);
        if m >= mnthr {
            if wntun {
                // Path 1 (zgesvd.f:340-349)
                maxwrk = n + lwork_zgeqrf;
                maxwrk = maxwrk.max(2 * n + lwork_zgebrd);
                if wntvo || wntvas {
                    maxwrk = maxwrk.max(2 * n + lwork_zungbr_p);
                }
                minwrk = 3 * n;
            } else {
                // Paths 2-9 (zgesvd.f:350-440): WRKBL from QR, Q, bidiagonal
                // reduction and the vector generators the path uses
                wrkbl = n + lwork_zgeqrf;
                let lwork_zungqr = if wntua {
                    lwork_zungqr_m
                } else {
                    lwork_zungqr_n
                };
                wrkbl = wrkbl.max(n + lwork_zungqr);
                wrkbl = wrkbl.max(2 * n + lwork_zgebrd);
                wrkbl = wrkbl.max(2 * n + lwork_zungbr_q);
                if wntvo || wntvas {
                    wrkbl = wrkbl.max(2 * n + lwork_zungbr_p);
                }
                if wntuo && (wntvn || wntvas) {
                    // Paths 2, 3
                    maxwrk = (n * n + wrkbl).max(n * n + m * n);
                } else if (wntus || wntua) && wntvo {
                    // Paths 5, 8
                    maxwrk = 2 * n * n + wrkbl;
                } else {
                    // Paths 4, 6, 7, 9
                    maxwrk = n * n + wrkbl;
                }
                minwrk = 2 * n + m;
            }
        } else {
            // Path 10 (zgesvd.f:441-465)
            lwork_zgebrd = gebrd(m, n);
            maxwrk = 2 * n + lwork_zgebrd;
            if wntus || wntuo {
                lwork_zungbr_q = ungbr(b'Q', m, n, n);
                maxwrk = maxwrk.max(2 * n + lwork_zungbr_q);
            }
            if wntua {
                lwork_zungbr_q = ungbr(b'Q', m, m, n);
                maxwrk = maxwrk.max(2 * n + lwork_zungbr_q);
            }
            if !wntvn {
                maxwrk = maxwrk.max(2 * n + lwork_zungbr_p);
            }
            minwrk = 2 * n + m;
        }
    } else if minmn > 0 {
        // Space needed for ZBDSQR is BDSPAC = 5*M (zgesvd.f:466-489)
        mnthr = ib(ilaenv_mnthr(ub(m), ub(n)));
        let lwork_zgelqf = gelqf(m);
        let lwork_zunglq_n = unglq(n);
        let lwork_zunglq_m = unglq(m);
        let mut lwork_zgebrd = gebrd(m, m);
        let mut lwork_zungbr_p = ungbr(b'P', m, m, m);
        let lwork_zungbr_q = ungbr(b'Q', m, m, m);
        if n >= mnthr {
            if wntvn {
                // Path 1t (zgesvd.f:491-500)
                maxwrk = m + lwork_zgelqf;
                maxwrk = maxwrk.max(2 * m + lwork_zgebrd);
                if wntuo || wntuas {
                    maxwrk = maxwrk.max(2 * m + lwork_zungbr_q);
                }
                minwrk = 3 * m;
            } else {
                // Paths 2t-9t (zgesvd.f:501-591)
                wrkbl = m + lwork_zgelqf;
                let lwork_zunglq = if wntva {
                    lwork_zunglq_n
                } else {
                    lwork_zunglq_m
                };
                wrkbl = wrkbl.max(m + lwork_zunglq);
                wrkbl = wrkbl.max(2 * m + lwork_zgebrd);
                wrkbl = wrkbl.max(2 * m + lwork_zungbr_p);
                if wntuo || wntuas {
                    wrkbl = wrkbl.max(2 * m + lwork_zungbr_q);
                }
                if wntvo && (wntun || wntuas) {
                    // Paths 2t, 3t
                    maxwrk = (m * m + wrkbl).max(m * m + m * n);
                } else if (wntvs || wntva) && wntuo {
                    // Paths 5t, 8t
                    maxwrk = 2 * m * m + wrkbl;
                } else {
                    // Paths 4t, 6t, 7t, 9t
                    maxwrk = m * m + wrkbl;
                }
                minwrk = 2 * m + n;
            }
        } else {
            // Path 10t (zgesvd.f:592-614)
            lwork_zgebrd = gebrd(m, n);
            maxwrk = 2 * m + lwork_zgebrd;
            if wntvs || wntvo {
                lwork_zungbr_p = ungbr(b'P', m, n, m);
                maxwrk = maxwrk.max(2 * m + lwork_zungbr_p);
            }
            if wntva {
                lwork_zungbr_p = ungbr(b'P', n, n, m);
                maxwrk = maxwrk.max(2 * m + lwork_zungbr_p);
            }
            if !wntun {
                maxwrk = maxwrk.max(2 * m + lwork_zungbr_q);
            }
            minwrk = 2 * m + n;
        }
    }
    maxwrk = maxwrk.max(minwrk);
    (minwrk, maxwrk, wrkbl, mnthr)
}

/// `ZGESVD(JOBU, JOBVT, M, N, A, LDA, S, U, LDU, VT, LDVT, WORK, -1,
/// RWORK, INFO)`: the optimal workspace `WORK(1) = MAXWRK`.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] for invalid `jobu`/`jobvt`.
pub fn zgesvd_query(
    jobu: u8,
    jobvt: u8,
    m: usize,
    n: usize,
) -> Result<usize, LapackError> {
    check_jobs(jobu, jobvt)?;
    let (_, maxwrk, _, _) = workspace(jobu, jobvt, to_i(m), to_i(n));
    Ok(to_u(maxwrk))
}

#[allow(clippy::cast_possible_wrap)]
fn to_i(x: usize) -> isize {
    x as isize
}

#[allow(clippy::cast_sign_loss)]
fn to_u(x: isize) -> usize {
    x as usize
}

fn check_jobs(jobu: u8, jobvt: u8) -> Result<(), LapackError> {
    let ju = b"ASON".iter().any(|&c| lsame(jobu, c));
    let jv = b"ASON".iter().any(|&c| lsame(jobvt, c));
    if !ju {
        return Err(bad("ZGESVD", -1));
    }
    if !jv || (lsame(jobu, b'O') && lsame(jobvt, b'O')) {
        return Err(bad("ZGESVD", -2));
    }
    Ok(())
}

/// `ZGESVD` (`SRC/zgesvd.f`): the SVD `A = U * SIGMA * V**H` of the complex
/// `m x n` `A`, any `JOBU`/`JOBVT` (`'A'`, `'S'`, `'O'`, `'N'`; not both
/// `'O'`). `s` receives the `min(m, n)` singular values in decreasing
/// order; `u` (`ldu`), `vt` (`ldvt`) and `a` receive what `JOBU`/`JOBVT`
/// ask for, as upstream. `lwork` is the declared complex workspace (at
/// least `MINWRK`; [`zgesvd_query`] gives the optimum): it selects the
/// workspace variant of each path and the block sizes, as upstream.
/// `rwork` needs `5*min(m, n)` entries.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream's argument checks
/// (`INFO = -1 .. -13`), or when an array is too short for the views upstream
/// passes; propagates errors of the routines called.
#[allow(clippy::too_many_arguments)]
pub fn zgesvd_full(
    jobu: u8,
    jobvt: u8,
    m: usize,
    n: usize,
    a: &mut [Cplx],
    lda: usize,
    s: &mut [f64],
    u: &mut [Cplx],
    ldu: usize,
    vt: &mut [Cplx],
    ldvt: usize,
    lwork: usize,
    rwork: &mut [f64],
) -> Result<ZgesvdInfo, LapackError> {
    zgesvd_impl(
        jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, lwork, rwork, None,
    )
}

/// [`zgesvd_full`] with `ZBDSQR`'s `TOLMUL` replaced (negative control
/// only; see [`super::zsvd::zgesvd_with_tolmul`]).
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names
)]
pub(crate) fn zgesvd_impl(
    jobu: u8,
    jobvt: u8,
    mu: usize,
    nu: usize,
    a: &mut [Cplx],
    ldau: usize,
    s: &mut [f64],
    u: &mut [Cplx],
    ldu: usize,
    vt: &mut [Cplx],
    ldvt: usize,
    lworku: usize,
    rwork: &mut [f64],
    tolmul: Option<f64>,
) -> Result<ZgesvdInfo, LapackError> {
    let (m, n, lda, lwork) = (to_i(mu), to_i(nu), to_i(ldau), to_i(lworku));
    let (ldu, ldvt) = (to_i(ldu), to_i(ldvt));
    // Test the input arguments (zgesvd.f:272-302)
    let minmn = m.min(n);
    let wntua = lsame(jobu, b'A');
    let wntus = lsame(jobu, b'S');
    let wntuas = wntua || wntus;
    let wntuo = lsame(jobu, b'O');
    let wntun = lsame(jobu, b'N');
    let wntva = lsame(jobvt, b'A');
    let wntvs = lsame(jobvt, b'S');
    let wntvas = wntva || wntvs;
    let wntvo = lsame(jobvt, b'O');
    let wntvn = lsame(jobvt, b'N');
    check_jobs(jobu, jobvt)?;
    if lda < m.max(1) {
        return Err(bad("ZGESVD", -6));
    } else if ldu < 1 || (wntuas && ldu < m) {
        return Err(bad("ZGESVD", -9));
    } else if ldvt < 1 || (wntva && ldvt < n) || (wntvs && ldvt < minmn) {
        return Err(bad("ZGESVD", -11));
    }
    // Compute workspace (zgesvd.f:311-622)
    let (minwrk, maxwrk, wrkbl, mnthr) = workspace(jobu, jobvt, m, n);
    if lwork < minwrk {
        return Err(bad("ZGESVD", -13));
    }
    #[allow(clippy::cast_precision_loss)]
    let work1 = maxwrk as f64;
    // Quick return if possible (zgesvd.f:625-627)
    if m == 0 || n == 0 {
        return Ok(ZgesvdInfo { work1, info: 0 });
    }
    if rwork.len() < 5 * mu.min(nu) {
        return Err(bad("ZGESVD", -14));
    }
    // Get machine constants (zgesvd.f:631-633)
    let eps = dlamch::PREC;
    let smlnum = dlamch::SFMIN.sqrt() / eps;
    let bignum = 1.0 / smlnum;
    // Scale A if max element outside range [SMLNUM,BIGNUM]
    // (zgesvd.f:637-646)
    let anrm = zlange(b'M', mu, nu, a, ldau)?;
    let mut iscl = 0;
    if anrm > 0.0 && anrm < smlnum {
        iscl = 1;
        zlascl_g(anrm, smlnum, mu, nu, a, ldau)?;
    } else if anrm > bignum {
        iscl = 1;
        zlascl_g(anrm, bignum, mu, nu, a, ldau)?;
    }
    let mut c = Ctx {
        a,
        u,
        vt,
        s,
        rwork,
        work: vec![CZERO; lworku],
        tolmul,
    };
    let flags = Flags {
        wntua,
        wntus,
        wntuas,
        wntuo,
        wntun,
        wntva,
        wntvs,
        wntvas,
        wntvo,
        wntvn,
    };
    let (info, ie) =
        paths(&mut c, m, n, lda, ldu, ldvt, lwork, mnthr, wrkbl, flags)?;
    // Undo scaling if necessary (zgesvd.f:3679-3692)
    if iscl == 1 {
        let mn = to_u(minmn);
        let ie0 = zo(ie)?;
        if anrm > bignum {
            dlascl_g(bignum, anrm, mn, 1, &mut *c.s, mn)?;
        }
        if info != 0 && anrm > bignum {
            dlascl_g(bignum, anrm, mn - 1, 1, &mut c.rwork[ie0..], mn)?;
        }
        if anrm < smlnum {
            dlascl_g(smlnum, anrm, mn, 1, &mut *c.s, mn)?;
        }
        if info != 0 && anrm < smlnum {
            dlascl_g(smlnum, anrm, mn - 1, 1, &mut c.rwork[ie0..], mn)?;
        }
    }
    Ok(ZgesvdInfo { work1, info })
}

/// The `JOBU`/`JOBVT` flags (`WNTUA` ... `WNTVN`).
#[derive(Debug, Clone, Copy)]
#[allow(clippy::struct_excessive_bools)]
struct Flags {
    wntua: bool,
    wntus: bool,
    wntuas: bool,
    wntuo: bool,
    wntun: bool,
    wntva: bool,
    wntvs: bool,
    wntvas: bool,
    wntvo: bool,
    wntvn: bool,
}

/// The paths of `ZGESVD` (`zgesvd.f:655-3677`), transcribed statement for
/// statement. Returns `(INFO, IE)`.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cognitive_complexity,
    clippy::similar_names,
    clippy::collapsible_else_if,
    clippy::needless_late_init,
    unused_assignments
)]
fn paths(
    c: &mut Ctx<'_>,
    m: isize,
    n: isize,
    lda: isize,
    ldu: isize,
    ldvt: isize,
    lwork: isize,
    mnthr: isize,
    wrkbl: isize,
    f: Flags,
) -> Result<(usize, isize), LapackError> {
    let Flags {
        wntua,
        wntus,
        wntuas,
        wntuo,
        wntun,
        wntva,
        wntvs,
        wntvas,
        wntvo,
        wntvn,
    } = f;
    let mut info: usize = 0;
    let (mut blk, mut chunk, mut i, mut ie, mut ir, mut irwork) =
        (0_isize, 0_isize, 0_isize, 0_isize, 0_isize, 0_isize);
    let (mut itau, mut itaup, mut itauq, mut iu, mut iwork) =
        (0_isize, 0_isize, 0_isize, 0_isize, 0_isize);
    let (mut ldwrkr, mut ldwrku, mut ncu, mut ncvt, mut nru, mut nrvt) =
        (0_isize, 0_isize, 0_isize, 0_isize, 0_isize, 0_isize);
    if m >= n {
        // A has at least as many rows as columns. If A has sufficiently
        // more rows than columns, first reduce using the QR
        // decomposition (if sufficient workspace available)
        if m >= mnthr {
            if wntun {
                // Path 1 (M much larger than N, JOBU='N') (zgesvd.f:665)
                // No left singular vectors to be computed
                itau = 1;
                iwork = itau + n;
                // Compute A=Q*R
                // (CWorkspace: need 2*N, prefer N+N*NB)
                // (RWorkspace: need 0)
                c.zgeqrf(
                    m,
                    n,
                    Z::A(0),
                    lda,
                    Z::W(zo(itau)?),
                    Z::W(zo(iwork)?),
                    lwork - iwork + 1,
                )?;
                // Zero out below R
                if n > 1 {
                    c.zlaset(
                        b'L',
                        n - 1,
                        n - 1,
                        CZERO,
                        CZERO,
                        Z::A(zi(2, 1, lda)?),
                        lda,
                    )?;
                }
                ie = 1;
                itauq = 1;
                itaup = itauq + n;
                iwork = itaup + n;
                // Bidiagonalize R in A
                // (CWorkspace: need 3*N, prefer 2*N+2*N*NB)
                // (RWorkspace: need N)
                c.zgebrd(
                    n,
                    n,
                    Z::A(0),
                    lda,
                    R::S(0),
                    R::Rw(zo(ie)?),
                    Z::W(zo(itauq)?),
                    Z::W(zo(itaup)?),
                    Z::W(zo(iwork)?),
                    lwork - iwork + 1,
                )?;
                ncvt = 0;
                if wntvo || wntvas {
                    // If right singular vectors desired, generate P'.
                    // (CWorkspace: need 3*N-1, prefer 2*N+(N-1)*NB)
                    // (RWorkspace: 0)
                    c.zungbr(
                        b'P',
                        n,
                        n,
                        n,
                        Z::A(0),
                        lda,
                        Z::W(zo(itaup)?),
                        Z::W(zo(iwork)?),
                        lwork - iwork + 1,
                    )?;
                    ncvt = n;
                }
                irwork = ie + n;
                // Perform bidiagonal QR iteration, computing right
                // singular vectors of A in A if desired
                // (CWorkspace: 0)
                // (RWorkspace: need BDSPAC)
                info = c.zbdsqr(
                    b'U',
                    n,
                    ncvt,
                    0,
                    0,
                    R::S(0),
                    R::Rw(zo(ie)?),
                    Z::A(0),
                    lda,
                    Z::Cdum,
                    1,
                    Z::Cdum,
                    1,
                    R::Rw(zo(irwork)?),
                )?;
                // If right singular vectors desired in VT, copy them there
                if wntvas {
                    c.zlacpy(b'F', n, n, Z::A(0), lda, Z::Vt(0), ldvt)?;
                }
            } else if wntuo && wntvn {
                // Path 2 (M much larger than N, JOBU='O', JOBVT='N') (zgesvd.f:724)
                // N left singular vectors to be overwritten on A and
                // no right singular vectors to be computed
                if lwork >= n * n + 3 * n {
                    // Sufficient workspace for a fast algorithm
                    ir = 1;
                    if lwork >= imax(wrkbl, lda * n) + lda * n {
                        // WORK(IU) is LDA by N, WORK(IR) is LDA by N
                        ldwrku = lda;
                        ldwrkr = lda;
                    } else if lwork >= imax(wrkbl, lda * n) + n * n {
                        // WORK(IU) is LDA by N, WORK(IR) is N by N
                        ldwrku = lda;
                        ldwrkr = n;
                    } else {
                        // WORK(IU) is LDWRKU by N, WORK(IR) is N by N
                        ldwrku = (lwork - n * n) / n;
                        ldwrkr = n;
                    }
                    itau = ir + ldwrkr * n;
                    iwork = itau + n;
                    // Compute A=Q*R
                    // (CWorkspace: need N*N+2*N, prefer N*N+N+N*NB)
                    // (RWorkspace: 0)
                    c.zgeqrf(
                        m,
                        n,
                        Z::A(0),
                        lda,
                        Z::W(zo(itau)?),
                        Z::W(zo(iwork)?),
                        lwork - iwork + 1,
                    )?;
                    // Copy R to WORK(IR) and zero out below it
                    c.zlacpy(b'U', n, n, Z::A(0), lda, Z::W(zo(ir)?), ldwrkr)?;
                    c.zlaset(
                        b'L',
                        n - 1,
                        n - 1,
                        CZERO,
                        CZERO,
                        Z::W(zo(ir + 1)?),
                        ldwrkr,
                    )?;
                    // Generate Q in A
                    // (CWorkspace: need N*N+2*N, prefer N*N+N+N*NB)
                    // (RWorkspace: 0)
                    c.zungqr(
                        m,
                        n,
                        n,
                        Z::A(0),
                        lda,
                        Z::W(zo(itau)?),
                        Z::W(zo(iwork)?),
                        lwork - iwork + 1,
                    )?;
                    ie = 1;
                    itauq = itau;
                    itaup = itauq + n;
                    iwork = itaup + n;
                    // Bidiagonalize R in WORK(IR)
                    // (CWorkspace: need N*N+3*N, prefer N*N+2*N+2*N*NB)
                    // (RWorkspace: need N)
                    c.zgebrd(
                        n,
                        n,
                        Z::W(zo(ir)?),
                        ldwrkr,
                        R::S(0),
                        R::Rw(zo(ie)?),
                        Z::W(zo(itauq)?),
                        Z::W(zo(itaup)?),
                        Z::W(zo(iwork)?),
                        lwork - iwork + 1,
                    )?;
                    // Generate left vectors bidiagonalizing R
                    // (CWorkspace: need N*N+3*N, prefer N*N+2*N+N*NB)
                    // (RWorkspace: need 0)
                    c.zungbr(
                        b'Q',
                        n,
                        n,
                        n,
                        Z::W(zo(ir)?),
                        ldwrkr,
                        Z::W(zo(itauq)?),
                        Z::W(zo(iwork)?),
                        lwork - iwork + 1,
                    )?;
                    irwork = ie + n;
                    // Perform bidiagonal QR iteration, computing left
                    // singular vectors of R in WORK(IR)
                    // (CWorkspace: need N*N)
                    // (RWorkspace: need BDSPAC)
                    info = c.zbdsqr(
                        b'U',
                        n,
                        0,
                        n,
                        0,
                        R::S(0),
                        R::Rw(zo(ie)?),
                        Z::Cdum,
                        1,
                        Z::W(zo(ir)?),
                        ldwrkr,
                        Z::Cdum,
                        1,
                        R::Rw(zo(irwork)?),
                    )?;
                    iu = itauq;
                    // Multiply Q in A by left singular vectors of R in
                    // WORK(IR), storing result in WORK(IU) and copying to A
                    // (CWorkspace: need N*N+N, prefer N*N+M*N)
                    // (RWorkspace: 0)
                    {
                        let (s0, e0, st) = (1, m, ldwrku);
                        i = s0;
                        let mut trip = (e0 - s0 + st) / st;
                        while trip > 0 {
                            chunk = imin(m - i + 1, ldwrku);
                            c.zgemm(
                                b'N',
                                b'N',
                                chunk,
                                n,
                                n,
                                CONE,
                                Z::A(zi(i, 1, lda)?),
                                lda,
                                Z::W(zo(ir)?),
                                ldwrkr,
                                CZERO,
                                Z::W(zo(iu)?),
                                ldwrku,
                            )?;
                            c.zlacpy(
                                b'F',
                                chunk,
                                n,
                                Z::W(zo(iu)?),
                                ldwrku,
                                Z::A(zi(i, 1, lda)?),
                                lda,
                            )?;
                            i += st;
                            trip -= 1;
                        }
                    }
                } else {
                    // Insufficient workspace for a fast algorithm
                    ie = 1;
                    itauq = 1;
                    itaup = itauq + n;
                    iwork = itaup + n;
                    // Bidiagonalize A
                    // (CWorkspace: need 2*N+M, prefer 2*N+(M+N)*NB)
                    // (RWorkspace: N)
                    c.zgebrd(
                        m,
                        n,
                        Z::A(0),
                        lda,
                        R::S(0),
                        R::Rw(zo(ie)?),
                        Z::W(zo(itauq)?),
                        Z::W(zo(itaup)?),
                        Z::W(zo(iwork)?),
                        lwork - iwork + 1,
                    )?;
                    // Generate left vectors bidiagonalizing A
                    // (CWorkspace: need 3*N, prefer 2*N+N*NB)
                    // (RWorkspace: 0)
                    c.zungbr(
                        b'Q',
                        m,
                        n,
                        n,
                        Z::A(0),
                        lda,
                        Z::W(zo(itauq)?),
                        Z::W(zo(iwork)?),
                        lwork - iwork + 1,
                    )?;
                    irwork = ie + n;
                    // Perform bidiagonal QR iteration, computing left
                    // singular vectors of A in A
                    // (CWorkspace: need 0)
                    // (RWorkspace: need BDSPAC)
                    info = c.zbdsqr(
                        b'U',
                        n,
                        0,
                        m,
                        0,
                        R::S(0),
                        R::Rw(zo(ie)?),
                        Z::Cdum,
                        1,
                        Z::A(0),
                        lda,
                        Z::Cdum,
                        1,
                        R::Rw(zo(irwork)?),
                    )?;
                }
            } else if wntuo && wntvas {
                // Path 3 (M much larger than N, JOBU='O', JOBVT='S' or 'A') (zgesvd.f:857)
                // N left singular vectors to be overwritten on A and
                // N right singular vectors to be computed in VT
                if lwork >= n * n + 3 * n {
                    // Sufficient workspace for a fast algorithm
                    ir = 1;
                    if lwork >= imax(wrkbl, lda * n) + lda * n {
                        // WORK(IU) is LDA by N and WORK(IR) is LDA by N
                        ldwrku = lda;
                        ldwrkr = lda;
                    } else if lwork >= imax(wrkbl, lda * n) + n * n {
                        // WORK(IU) is LDA by N and WORK(IR) is N by N
                        ldwrku = lda;
                        ldwrkr = n;
                    } else {
                        // WORK(IU) is LDWRKU by N and WORK(IR) is N by N
                        ldwrku = (lwork - n * n) / n;
                        ldwrkr = n;
                    }
                    itau = ir + ldwrkr * n;
                    iwork = itau + n;
                    // Compute A=Q*R
                    // (CWorkspace: need N*N+2*N, prefer N*N+N+N*NB)
                    // (RWorkspace: 0)
                    c.zgeqrf(
                        m,
                        n,
                        Z::A(0),
                        lda,
                        Z::W(zo(itau)?),
                        Z::W(zo(iwork)?),
                        lwork - iwork + 1,
                    )?;
                    // Copy R to VT, zeroing out below it
                    c.zlacpy(b'U', n, n, Z::A(0), lda, Z::Vt(0), ldvt)?;
                    if n > 1 {
                        c.zlaset(
                            b'L',
                            n - 1,
                            n - 1,
                            CZERO,
                            CZERO,
                            Z::Vt(zi(2, 1, ldvt)?),
                            ldvt,
                        )?;
                    }
                    // Generate Q in A
                    // (CWorkspace: need N*N+2*N, prefer N*N+N+N*NB)
                    // (RWorkspace: 0)
                    c.zungqr(
                        m,
                        n,
                        n,
                        Z::A(0),
                        lda,
                        Z::W(zo(itau)?),
                        Z::W(zo(iwork)?),
                        lwork - iwork + 1,
                    )?;
                    ie = 1;
                    itauq = itau;
                    itaup = itauq + n;
                    iwork = itaup + n;
                    // Bidiagonalize R in VT, copying result to WORK(IR)
                    // (CWorkspace: need N*N+3*N, prefer N*N+2*N+2*N*NB)
                    // (RWorkspace: need N)
                    c.zgebrd(
                        n,
                        n,
                        Z::Vt(0),
                        ldvt,
                        R::S(0),
                        R::Rw(zo(ie)?),
                        Z::W(zo(itauq)?),
                        Z::W(zo(itaup)?),
                        Z::W(zo(iwork)?),
                        lwork - iwork + 1,
                    )?;
                    c.zlacpy(
                        b'L',
                        n,
                        n,
                        Z::Vt(0),
                        ldvt,
                        Z::W(zo(ir)?),
                        ldwrkr,
                    )?;
                    // Generate left vectors bidiagonalizing R in WORK(IR)
                    // (CWorkspace: need N*N+3*N, prefer N*N+2*N+N*NB)
                    // (RWorkspace: 0)
                    c.zungbr(
                        b'Q',
                        n,
                        n,
                        n,
                        Z::W(zo(ir)?),
                        ldwrkr,
                        Z::W(zo(itauq)?),
                        Z::W(zo(iwork)?),
                        lwork - iwork + 1,
                    )?;
                    // Generate right vectors bidiagonalizing R in VT
                    // (CWorkspace: need N*N+3*N-1, prefer N*N+2*N+(N-1)*NB)
                    // (RWorkspace: 0)
                    c.zungbr(
                        b'P',
                        n,
                        n,
                        n,
                        Z::Vt(0),
                        ldvt,
                        Z::W(zo(itaup)?),
                        Z::W(zo(iwork)?),
                        lwork - iwork + 1,
                    )?;
                    irwork = ie + n;
                    // Perform bidiagonal QR iteration, computing left
                    // singular vectors of R in WORK(IR) and computing right
                    // singular vectors of R in VT
                    // (CWorkspace: need N*N)
                    // (RWorkspace: need BDSPAC)
                    info = c.zbdsqr(
                        b'U',
                        n,
                        n,
                        n,
                        0,
                        R::S(0),
                        R::Rw(zo(ie)?),
                        Z::Vt(0),
                        ldvt,
                        Z::W(zo(ir)?),
                        ldwrkr,
                        Z::Cdum,
                        1,
                        R::Rw(zo(irwork)?),
                    )?;
                    iu = itauq;
                    // Multiply Q in A by left singular vectors of R in
                    // WORK(IR), storing result in WORK(IU) and copying to A
                    // (CWorkspace: need N*N+N, prefer N*N+M*N)
                    // (RWorkspace: 0)
                    {
                        let (s0, e0, st) = (1, m, ldwrku);
                        i = s0;
                        let mut trip = (e0 - s0 + st) / st;
                        while trip > 0 {
                            chunk = imin(m - i + 1, ldwrku);
                            c.zgemm(
                                b'N',
                                b'N',
                                chunk,
                                n,
                                n,
                                CONE,
                                Z::A(zi(i, 1, lda)?),
                                lda,
                                Z::W(zo(ir)?),
                                ldwrkr,
                                CZERO,
                                Z::W(zo(iu)?),
                                ldwrku,
                            )?;
                            c.zlacpy(
                                b'F',
                                chunk,
                                n,
                                Z::W(zo(iu)?),
                                ldwrku,
                                Z::A(zi(i, 1, lda)?),
                                lda,
                            )?;
                            i += st;
                            trip -= 1;
                        }
                    }
                } else {
                    // Insufficient workspace for a fast algorithm
                    itau = 1;
                    iwork = itau + n;
                    // Compute A=Q*R
                    // (CWorkspace: need 2*N, prefer N+N*NB)
                    // (RWorkspace: 0)
                    c.zgeqrf(
                        m,
                        n,
                        Z::A(0),
                        lda,
                        Z::W(zo(itau)?),
                        Z::W(zo(iwork)?),
                        lwork - iwork + 1,
                    )?;
                    // Copy R to VT, zeroing out below it
                    c.zlacpy(b'U', n, n, Z::A(0), lda, Z::Vt(0), ldvt)?;
                    if n > 1 {
                        c.zlaset(
                            b'L',
                            n - 1,
                            n - 1,
                            CZERO,
                            CZERO,
                            Z::Vt(zi(2, 1, ldvt)?),
                            ldvt,
                        )?;
                    }
                    // Generate Q in A
                    // (CWorkspace: need 2*N, prefer N+N*NB)
                    // (RWorkspace: 0)
                    c.zungqr(
                        m,
                        n,
                        n,
                        Z::A(0),
                        lda,
                        Z::W(zo(itau)?),
                        Z::W(zo(iwork)?),
                        lwork - iwork + 1,
                    )?;
                    ie = 1;
                    itauq = itau;
                    itaup = itauq + n;
                    iwork = itaup + n;
                    // Bidiagonalize R in VT
                    // (CWorkspace: need 3*N, prefer 2*N+2*N*NB)
                    // (RWorkspace: N)
                    c.zgebrd(
                        n,
                        n,
                        Z::Vt(0),
                        ldvt,
                        R::S(0),
                        R::Rw(zo(ie)?),
                        Z::W(zo(itauq)?),
                        Z::W(zo(itaup)?),
                        Z::W(zo(iwork)?),
                        lwork - iwork + 1,
                    )?;
                    // Multiply Q in A by left vectors bidiagonalizing R
                    // (CWorkspace: need 2*N+M, prefer 2*N+M*NB)
                    // (RWorkspace: 0)
                    c.zunmbr(
                        b'Q',
                        b'R',
                        b'N',
                        m,
                        n,
                        n,
                        Z::Vt(0),
                        ldvt,
                        Z::W(zo(itauq)?),
                        Z::A(0),
                        lda,
                        Z::W(zo(iwork)?),
                        lwork - iwork + 1,
                    )?;
                    // Generate right vectors bidiagonalizing R in VT
                    // (CWorkspace: need 3*N-1, prefer 2*N+(N-1)*NB)
                    // (RWorkspace: 0)
                    c.zungbr(
                        b'P',
                        n,
                        n,
                        n,
                        Z::Vt(0),
                        ldvt,
                        Z::W(zo(itaup)?),
                        Z::W(zo(iwork)?),
                        lwork - iwork + 1,
                    )?;
                    irwork = ie + n;
                    // Perform bidiagonal QR iteration, computing left
                    // singular vectors of A in A and computing right
                    // singular vectors of A in VT
                    // (CWorkspace: 0)
                    // (RWorkspace: need BDSPAC)
                    info = c.zbdsqr(
                        b'U',
                        n,
                        n,
                        m,
                        0,
                        R::S(0),
                        R::Rw(zo(ie)?),
                        Z::Vt(0),
                        ldvt,
                        Z::A(0),
                        lda,
                        Z::Cdum,
                        1,
                        R::Rw(zo(irwork)?),
                    )?;
                }
            } else if wntus {
                if wntvn {
                    // Path 4 (M much larger than N, JOBU='S', JOBVT='N') (zgesvd.f:1035)
                    // N left singular vectors to be computed in U and
                    // no right singular vectors to be computed
                    if lwork >= n * n + 3 * n {
                        // Sufficient workspace for a fast algorithm
                        ir = 1;
                        if lwork >= wrkbl + lda * n {
                            // WORK(IR) is LDA by N
                            ldwrkr = lda;
                        } else {
                            // WORK(IR) is N by N
                            ldwrkr = n;
                        }
                        itau = ir + ldwrkr * n;
                        iwork = itau + n;
                        // Compute A=Q*R
                        // (CWorkspace: need N*N+2*N, prefer N*N+N+N*NB)
                        // (RWorkspace: 0)
                        c.zgeqrf(
                            m,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Copy R to WORK(IR), zeroing out below it
                        c.zlacpy(
                            b'U',
                            n,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(ir)?),
                            ldwrkr,
                        )?;
                        c.zlaset(
                            b'L',
                            n - 1,
                            n - 1,
                            CZERO,
                            CZERO,
                            Z::W(zo(ir + 1)?),
                            ldwrkr,
                        )?;
                        // Generate Q in A
                        // (CWorkspace: need N*N+2*N, prefer N*N+N+N*NB)
                        // (RWorkspace: 0)
                        c.zungqr(
                            m,
                            n,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        ie = 1;
                        itauq = itau;
                        itaup = itauq + n;
                        iwork = itaup + n;
                        // Bidiagonalize R in WORK(IR)
                        // (CWorkspace: need N*N+3*N, prefer N*N+2*N+2*N*NB)
                        // (RWorkspace: need N)
                        c.zgebrd(
                            n,
                            n,
                            Z::W(zo(ir)?),
                            ldwrkr,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::W(zo(itauq)?),
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Generate left vectors bidiagonalizing R in WORK(IR)
                        // (CWorkspace: need N*N+3*N, prefer N*N+2*N+N*NB)
                        // (RWorkspace: 0)
                        c.zungbr(
                            b'Q',
                            n,
                            n,
                            n,
                            Z::W(zo(ir)?),
                            ldwrkr,
                            Z::W(zo(itauq)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        irwork = ie + n;
                        // Perform bidiagonal QR iteration, computing left
                        // singular vectors of R in WORK(IR)
                        // (CWorkspace: need N*N)
                        // (RWorkspace: need BDSPAC)
                        info = c.zbdsqr(
                            b'U',
                            n,
                            0,
                            n,
                            0,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::Cdum,
                            1,
                            Z::W(zo(ir)?),
                            ldwrkr,
                            Z::Cdum,
                            1,
                            R::Rw(zo(irwork)?),
                        )?;
                        // Multiply Q in A by left singular vectors of R in
                        // WORK(IR), storing result in U
                        // (CWorkspace: need N*N)
                        // (RWorkspace: 0)
                        c.zgemm(
                            b'N',
                            b'N',
                            m,
                            n,
                            n,
                            CONE,
                            Z::A(0),
                            lda,
                            Z::W(zo(ir)?),
                            ldwrkr,
                            CZERO,
                            Z::U(0),
                            ldu,
                        )?;
                    } else {
                        // Insufficient workspace for a fast algorithm
                        itau = 1;
                        iwork = itau + n;
                        // Compute A=Q*R, copying result to U
                        // (CWorkspace: need 2*N, prefer N+N*NB)
                        // (RWorkspace: 0)
                        c.zgeqrf(
                            m,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        c.zlacpy(b'L', m, n, Z::A(0), lda, Z::U(0), ldu)?;
                        // Generate Q in U
                        // (CWorkspace: need 2*N, prefer N+N*NB)
                        // (RWorkspace: 0)
                        c.zungqr(
                            m,
                            n,
                            n,
                            Z::U(0),
                            ldu,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        ie = 1;
                        itauq = itau;
                        itaup = itauq + n;
                        iwork = itaup + n;
                        // Zero out below R in A
                        if n > 1 {
                            c.zlaset(
                                b'L',
                                n - 1,
                                n - 1,
                                CZERO,
                                CZERO,
                                Z::A(zi(2, 1, lda)?),
                                lda,
                            )?;
                        }
                        // Bidiagonalize R in A
                        // (CWorkspace: need 3*N, prefer 2*N+2*N*NB)
                        // (RWorkspace: need N)
                        c.zgebrd(
                            n,
                            n,
                            Z::A(0),
                            lda,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::W(zo(itauq)?),
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Multiply Q in U by left vectors bidiagonalizing R
                        // (CWorkspace: need 2*N+M, prefer 2*N+M*NB)
                        // (RWorkspace: 0)
                        c.zunmbr(
                            b'Q',
                            b'R',
                            b'N',
                            m,
                            n,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(itauq)?),
                            Z::U(0),
                            ldu,
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        irwork = ie + n;
                        // Perform bidiagonal QR iteration, computing left
                        // singular vectors of A in U
                        // (CWorkspace: 0)
                        // (RWorkspace: need BDSPAC)
                        info = c.zbdsqr(
                            b'U',
                            n,
                            0,
                            m,
                            0,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::Cdum,
                            1,
                            Z::U(0),
                            ldu,
                            Z::Cdum,
                            1,
                            R::Rw(zo(irwork)?),
                        )?;
                    }
                } else if wntvo {
                    // Path 5 (M much larger than N, JOBU='S', JOBVT='O') (zgesvd.f:1181)
                    // N left singular vectors to be computed in U and
                    // N right singular vectors to be overwritten on A
                    if lwork >= 2 * n * n + 3 * n {
                        // Sufficient workspace for a fast algorithm
                        iu = 1;
                        if lwork >= wrkbl + 2 * lda * n {
                            // WORK(IU) is LDA by N and WORK(IR) is LDA by N
                            ldwrku = lda;
                            ir = iu + ldwrku * n;
                            ldwrkr = lda;
                        } else if lwork >= wrkbl + (lda + n) * n {
                            // WORK(IU) is LDA by N and WORK(IR) is N by N
                            ldwrku = lda;
                            ir = iu + ldwrku * n;
                            ldwrkr = n;
                        } else {
                            // WORK(IU) is N by N and WORK(IR) is N by N
                            ldwrku = n;
                            ir = iu + ldwrku * n;
                            ldwrkr = n;
                        }
                        itau = ir + ldwrkr * n;
                        iwork = itau + n;
                        // Compute A=Q*R
                        // (CWorkspace: need 2*N*N+2*N, prefer 2*N*N+N+N*NB)
                        // (RWorkspace: 0)
                        c.zgeqrf(
                            m,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Copy R to WORK(IU), zeroing out below it
                        c.zlacpy(
                            b'U',
                            n,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(iu)?),
                            ldwrku,
                        )?;
                        c.zlaset(
                            b'L',
                            n - 1,
                            n - 1,
                            CZERO,
                            CZERO,
                            Z::W(zo(iu + 1)?),
                            ldwrku,
                        )?;
                        // Generate Q in A
                        // (CWorkspace: need 2*N*N+2*N, prefer 2*N*N+N+N*NB)
                        // (RWorkspace: 0)
                        c.zungqr(
                            m,
                            n,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        ie = 1;
                        itauq = itau;
                        itaup = itauq + n;
                        iwork = itaup + n;
                        // Bidiagonalize R in WORK(IU), copying result to
                        // WORK(IR)
                        // (CWorkspace: need   2*N*N+3*N,
                        // prefer 2*N*N+2*N+2*N*NB)
                        // (RWorkspace: need   N)
                        c.zgebrd(
                            n,
                            n,
                            Z::W(zo(iu)?),
                            ldwrku,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::W(zo(itauq)?),
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        c.zlacpy(
                            b'U',
                            n,
                            n,
                            Z::W(zo(iu)?),
                            ldwrku,
                            Z::W(zo(ir)?),
                            ldwrkr,
                        )?;
                        // Generate left bidiagonalizing vectors in WORK(IU)
                        // (CWorkspace: need 2*N*N+3*N, prefer 2*N*N+2*N+N*NB)
                        // (RWorkspace: 0)
                        c.zungbr(
                            b'Q',
                            n,
                            n,
                            n,
                            Z::W(zo(iu)?),
                            ldwrku,
                            Z::W(zo(itauq)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Generate right bidiagonalizing vectors in WORK(IR)
                        // (CWorkspace: need   2*N*N+3*N-1,
                        // prefer 2*N*N+2*N+(N-1)*NB)
                        // (RWorkspace: 0)
                        c.zungbr(
                            b'P',
                            n,
                            n,
                            n,
                            Z::W(zo(ir)?),
                            ldwrkr,
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        irwork = ie + n;
                        // Perform bidiagonal QR iteration, computing left
                        // singular vectors of R in WORK(IU) and computing
                        // right singular vectors of R in WORK(IR)
                        // (CWorkspace: need 2*N*N)
                        // (RWorkspace: need BDSPAC)
                        info = c.zbdsqr(
                            b'U',
                            n,
                            n,
                            n,
                            0,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::W(zo(ir)?),
                            ldwrkr,
                            Z::W(zo(iu)?),
                            ldwrku,
                            Z::Cdum,
                            1,
                            R::Rw(zo(irwork)?),
                        )?;
                        // Multiply Q in A by left singular vectors of R in
                        // WORK(IU), storing result in U
                        // (CWorkspace: need N*N)
                        // (RWorkspace: 0)
                        c.zgemm(
                            b'N',
                            b'N',
                            m,
                            n,
                            n,
                            CONE,
                            Z::A(0),
                            lda,
                            Z::W(zo(iu)?),
                            ldwrku,
                            CZERO,
                            Z::U(0),
                            ldu,
                        )?;
                        // Copy right singular vectors of R to A
                        // (CWorkspace: need N*N)
                        // (RWorkspace: 0)
                        c.zlacpy(
                            b'F',
                            n,
                            n,
                            Z::W(zo(ir)?),
                            ldwrkr,
                            Z::A(0),
                            lda,
                        )?;
                    } else {
                        // Insufficient workspace for a fast algorithm
                        itau = 1;
                        iwork = itau + n;
                        // Compute A=Q*R, copying result to U
                        // (CWorkspace: need 2*N, prefer N+N*NB)
                        // (RWorkspace: 0)
                        c.zgeqrf(
                            m,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        c.zlacpy(b'L', m, n, Z::A(0), lda, Z::U(0), ldu)?;
                        // Generate Q in U
                        // (CWorkspace: need 2*N, prefer N+N*NB)
                        // (RWorkspace: 0)
                        c.zungqr(
                            m,
                            n,
                            n,
                            Z::U(0),
                            ldu,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        ie = 1;
                        itauq = itau;
                        itaup = itauq + n;
                        iwork = itaup + n;
                        // Zero out below R in A
                        if n > 1 {
                            c.zlaset(
                                b'L',
                                n - 1,
                                n - 1,
                                CZERO,
                                CZERO,
                                Z::A(zi(2, 1, lda)?),
                                lda,
                            )?;
                        }
                        // Bidiagonalize R in A
                        // (CWorkspace: need 3*N, prefer 2*N+2*N*NB)
                        // (RWorkspace: need N)
                        c.zgebrd(
                            n,
                            n,
                            Z::A(0),
                            lda,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::W(zo(itauq)?),
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Multiply Q in U by left vectors bidiagonalizing R
                        // (CWorkspace: need 2*N+M, prefer 2*N+M*NB)
                        // (RWorkspace: 0)
                        c.zunmbr(
                            b'Q',
                            b'R',
                            b'N',
                            m,
                            n,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(itauq)?),
                            Z::U(0),
                            ldu,
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Generate right vectors bidiagonalizing R in A
                        // (CWorkspace: need 3*N-1, prefer 2*N+(N-1)*NB)
                        // (RWorkspace: 0)
                        c.zungbr(
                            b'P',
                            n,
                            n,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        irwork = ie + n;
                        // Perform bidiagonal QR iteration, computing left
                        // singular vectors of A in U and computing right
                        // singular vectors of A in A
                        // (CWorkspace: 0)
                        // (RWorkspace: need BDSPAC)
                        info = c.zbdsqr(
                            b'U',
                            n,
                            n,
                            m,
                            0,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::A(0),
                            lda,
                            Z::U(0),
                            ldu,
                            Z::Cdum,
                            1,
                            R::Rw(zo(irwork)?),
                        )?;
                    }
                } else if wntvas {
                    // Path 6 (M much larger than N, JOBU='S', JOBVT='S' (zgesvd.f:1368)
                    // or 'A')
                    // N left singular vectors to be computed in U and
                    // N right singular vectors to be computed in VT
                    if lwork >= n * n + 3 * n {
                        // Sufficient workspace for a fast algorithm
                        iu = 1;
                        if lwork >= wrkbl + lda * n {
                            // WORK(IU) is LDA by N
                            ldwrku = lda;
                        } else {
                            // WORK(IU) is N by N
                            ldwrku = n;
                        }
                        itau = iu + ldwrku * n;
                        iwork = itau + n;
                        // Compute A=Q*R
                        // (CWorkspace: need N*N+2*N, prefer N*N+N+N*NB)
                        // (RWorkspace: 0)
                        c.zgeqrf(
                            m,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Copy R to WORK(IU), zeroing out below it
                        c.zlacpy(
                            b'U',
                            n,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(iu)?),
                            ldwrku,
                        )?;
                        c.zlaset(
                            b'L',
                            n - 1,
                            n - 1,
                            CZERO,
                            CZERO,
                            Z::W(zo(iu + 1)?),
                            ldwrku,
                        )?;
                        // Generate Q in A
                        // (CWorkspace: need N*N+2*N, prefer N*N+N+N*NB)
                        // (RWorkspace: 0)
                        c.zungqr(
                            m,
                            n,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        ie = 1;
                        itauq = itau;
                        itaup = itauq + n;
                        iwork = itaup + n;
                        // Bidiagonalize R in WORK(IU), copying result to VT
                        // (CWorkspace: need N*N+3*N, prefer N*N+2*N+2*N*NB)
                        // (RWorkspace: need N)
                        c.zgebrd(
                            n,
                            n,
                            Z::W(zo(iu)?),
                            ldwrku,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::W(zo(itauq)?),
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        c.zlacpy(
                            b'U',
                            n,
                            n,
                            Z::W(zo(iu)?),
                            ldwrku,
                            Z::Vt(0),
                            ldvt,
                        )?;
                        // Generate left bidiagonalizing vectors in WORK(IU)
                        // (CWorkspace: need N*N+3*N, prefer N*N+2*N+N*NB)
                        // (RWorkspace: 0)
                        c.zungbr(
                            b'Q',
                            n,
                            n,
                            n,
                            Z::W(zo(iu)?),
                            ldwrku,
                            Z::W(zo(itauq)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Generate right bidiagonalizing vectors in VT
                        // (CWorkspace: need   N*N+3*N-1,
                        // prefer N*N+2*N+(N-1)*NB)
                        // (RWorkspace: 0)
                        c.zungbr(
                            b'P',
                            n,
                            n,
                            n,
                            Z::Vt(0),
                            ldvt,
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        irwork = ie + n;
                        // Perform bidiagonal QR iteration, computing left
                        // singular vectors of R in WORK(IU) and computing
                        // right singular vectors of R in VT
                        // (CWorkspace: need N*N)
                        // (RWorkspace: need BDSPAC)
                        info = c.zbdsqr(
                            b'U',
                            n,
                            n,
                            n,
                            0,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::Vt(0),
                            ldvt,
                            Z::W(zo(iu)?),
                            ldwrku,
                            Z::Cdum,
                            1,
                            R::Rw(zo(irwork)?),
                        )?;
                        // Multiply Q in A by left singular vectors of R in
                        // WORK(IU), storing result in U
                        // (CWorkspace: need N*N)
                        // (RWorkspace: 0)
                        c.zgemm(
                            b'N',
                            b'N',
                            m,
                            n,
                            n,
                            CONE,
                            Z::A(0),
                            lda,
                            Z::W(zo(iu)?),
                            ldwrku,
                            CZERO,
                            Z::U(0),
                            ldu,
                        )?;
                    } else {
                        // Insufficient workspace for a fast algorithm
                        itau = 1;
                        iwork = itau + n;
                        // Compute A=Q*R, copying result to U
                        // (CWorkspace: need 2*N, prefer N+N*NB)
                        // (RWorkspace: 0)
                        c.zgeqrf(
                            m,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        c.zlacpy(b'L', m, n, Z::A(0), lda, Z::U(0), ldu)?;
                        // Generate Q in U
                        // (CWorkspace: need 2*N, prefer N+N*NB)
                        // (RWorkspace: 0)
                        c.zungqr(
                            m,
                            n,
                            n,
                            Z::U(0),
                            ldu,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Copy R to VT, zeroing out below it
                        c.zlacpy(b'U', n, n, Z::A(0), lda, Z::Vt(0), ldvt)?;
                        if n > 1 {
                            c.zlaset(
                                b'L',
                                n - 1,
                                n - 1,
                                CZERO,
                                CZERO,
                                Z::Vt(zi(2, 1, ldvt)?),
                                ldvt,
                            )?;
                        }
                        ie = 1;
                        itauq = itau;
                        itaup = itauq + n;
                        iwork = itaup + n;
                        // Bidiagonalize R in VT
                        // (CWorkspace: need 3*N, prefer 2*N+2*N*NB)
                        // (RWorkspace: need N)
                        c.zgebrd(
                            n,
                            n,
                            Z::Vt(0),
                            ldvt,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::W(zo(itauq)?),
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Multiply Q in U by left bidiagonalizing vectors
                        // in VT
                        // (CWorkspace: need 2*N+M, prefer 2*N+M*NB)
                        // (RWorkspace: 0)
                        c.zunmbr(
                            b'Q',
                            b'R',
                            b'N',
                            m,
                            n,
                            n,
                            Z::Vt(0),
                            ldvt,
                            Z::W(zo(itauq)?),
                            Z::U(0),
                            ldu,
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Generate right bidiagonalizing vectors in VT
                        // (CWorkspace: need 3*N-1, prefer 2*N+(N-1)*NB)
                        // (RWorkspace: 0)
                        c.zungbr(
                            b'P',
                            n,
                            n,
                            n,
                            Z::Vt(0),
                            ldvt,
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        irwork = ie + n;
                        // Perform bidiagonal QR iteration, computing left
                        // singular vectors of A in U and computing right
                        // singular vectors of A in VT
                        // (CWorkspace: 0)
                        // (RWorkspace: need BDSPAC)
                        info = c.zbdsqr(
                            b'U',
                            n,
                            n,
                            m,
                            0,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::Vt(0),
                            ldvt,
                            Z::U(0),
                            ldu,
                            Z::Cdum,
                            1,
                            R::Rw(zo(irwork)?),
                        )?;
                    }
                }
            } else if wntua {
                if wntvn {
                    // Path 7 (M much larger than N, JOBU='A', JOBVT='N') (zgesvd.f:1539)
                    // M left singular vectors to be computed in U and
                    // no right singular vectors to be computed
                    if lwork >= n * n + imax(n + m, 3 * n) {
                        // Sufficient workspace for a fast algorithm
                        ir = 1;
                        if lwork >= wrkbl + lda * n {
                            // WORK(IR) is LDA by N
                            ldwrkr = lda;
                        } else {
                            // WORK(IR) is N by N
                            ldwrkr = n;
                        }
                        itau = ir + ldwrkr * n;
                        iwork = itau + n;
                        // Compute A=Q*R, copying result to U
                        // (CWorkspace: need N*N+2*N, prefer N*N+N+N*NB)
                        // (RWorkspace: 0)
                        c.zgeqrf(
                            m,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        c.zlacpy(b'L', m, n, Z::A(0), lda, Z::U(0), ldu)?;
                        // Copy R to WORK(IR), zeroing out below it
                        c.zlacpy(
                            b'U',
                            n,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(ir)?),
                            ldwrkr,
                        )?;
                        c.zlaset(
                            b'L',
                            n - 1,
                            n - 1,
                            CZERO,
                            CZERO,
                            Z::W(zo(ir + 1)?),
                            ldwrkr,
                        )?;
                        // Generate Q in U
                        // (CWorkspace: need N*N+N+M, prefer N*N+N+M*NB)
                        // (RWorkspace: 0)
                        c.zungqr(
                            m,
                            m,
                            n,
                            Z::U(0),
                            ldu,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        ie = 1;
                        itauq = itau;
                        itaup = itauq + n;
                        iwork = itaup + n;
                        // Bidiagonalize R in WORK(IR)
                        // (CWorkspace: need N*N+3*N, prefer N*N+2*N+2*N*NB)
                        // (RWorkspace: need N)
                        c.zgebrd(
                            n,
                            n,
                            Z::W(zo(ir)?),
                            ldwrkr,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::W(zo(itauq)?),
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Generate left bidiagonalizing vectors in WORK(IR)
                        // (CWorkspace: need N*N+3*N, prefer N*N+2*N+N*NB)
                        // (RWorkspace: 0)
                        c.zungbr(
                            b'Q',
                            n,
                            n,
                            n,
                            Z::W(zo(ir)?),
                            ldwrkr,
                            Z::W(zo(itauq)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        irwork = ie + n;
                        // Perform bidiagonal QR iteration, computing left
                        // singular vectors of R in WORK(IR)
                        // (CWorkspace: need N*N)
                        // (RWorkspace: need BDSPAC)
                        info = c.zbdsqr(
                            b'U',
                            n,
                            0,
                            n,
                            0,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::Cdum,
                            1,
                            Z::W(zo(ir)?),
                            ldwrkr,
                            Z::Cdum,
                            1,
                            R::Rw(zo(irwork)?),
                        )?;
                        // Multiply Q in U by left singular vectors of R in
                        // WORK(IR), storing result in A
                        // (CWorkspace: need N*N)
                        // (RWorkspace: 0)
                        c.zgemm(
                            b'N',
                            b'N',
                            m,
                            n,
                            n,
                            CONE,
                            Z::U(0),
                            ldu,
                            Z::W(zo(ir)?),
                            ldwrkr,
                            CZERO,
                            Z::A(0),
                            lda,
                        )?;
                        // Copy left singular vectors of A from A to U
                        c.zlacpy(b'F', m, n, Z::A(0), lda, Z::U(0), ldu)?;
                    } else {
                        // Insufficient workspace for a fast algorithm
                        itau = 1;
                        iwork = itau + n;
                        // Compute A=Q*R, copying result to U
                        // (CWorkspace: need 2*N, prefer N+N*NB)
                        // (RWorkspace: 0)
                        c.zgeqrf(
                            m,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        c.zlacpy(b'L', m, n, Z::A(0), lda, Z::U(0), ldu)?;
                        // Generate Q in U
                        // (CWorkspace: need N+M, prefer N+M*NB)
                        // (RWorkspace: 0)
                        c.zungqr(
                            m,
                            m,
                            n,
                            Z::U(0),
                            ldu,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        ie = 1;
                        itauq = itau;
                        itaup = itauq + n;
                        iwork = itaup + n;
                        // Zero out below R in A
                        if n > 1 {
                            c.zlaset(
                                b'L',
                                n - 1,
                                n - 1,
                                CZERO,
                                CZERO,
                                Z::A(zi(2, 1, lda)?),
                                lda,
                            )?;
                        }
                        // Bidiagonalize R in A
                        // (CWorkspace: need 3*N, prefer 2*N+2*N*NB)
                        // (RWorkspace: need N)
                        c.zgebrd(
                            n,
                            n,
                            Z::A(0),
                            lda,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::W(zo(itauq)?),
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Multiply Q in U by left bidiagonalizing vectors
                        // in A
                        // (CWorkspace: need 2*N+M, prefer 2*N+M*NB)
                        // (RWorkspace: 0)
                        c.zunmbr(
                            b'Q',
                            b'R',
                            b'N',
                            m,
                            n,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(itauq)?),
                            Z::U(0),
                            ldu,
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        irwork = ie + n;
                        // Perform bidiagonal QR iteration, computing left
                        // singular vectors of A in U
                        // (CWorkspace: 0)
                        // (RWorkspace: need BDSPAC)
                        info = c.zbdsqr(
                            b'U',
                            n,
                            0,
                            m,
                            0,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::Cdum,
                            1,
                            Z::U(0),
                            ldu,
                            Z::Cdum,
                            1,
                            R::Rw(zo(irwork)?),
                        )?;
                    }
                } else if wntvo {
                    // Path 8 (M much larger than N, JOBU='A', JOBVT='O') (zgesvd.f:1691)
                    // M left singular vectors to be computed in U and
                    // N right singular vectors to be overwritten on A
                    if lwork >= 2 * n * n + imax(n + m, 3 * n) {
                        // Sufficient workspace for a fast algorithm
                        iu = 1;
                        if lwork >= wrkbl + 2 * lda * n {
                            // WORK(IU) is LDA by N and WORK(IR) is LDA by N
                            ldwrku = lda;
                            ir = iu + ldwrku * n;
                            ldwrkr = lda;
                        } else if lwork >= wrkbl + (lda + n) * n {
                            // WORK(IU) is LDA by N and WORK(IR) is N by N
                            ldwrku = lda;
                            ir = iu + ldwrku * n;
                            ldwrkr = n;
                        } else {
                            // WORK(IU) is N by N and WORK(IR) is N by N
                            ldwrku = n;
                            ir = iu + ldwrku * n;
                            ldwrkr = n;
                        }
                        itau = ir + ldwrkr * n;
                        iwork = itau + n;
                        // Compute A=Q*R, copying result to U
                        // (CWorkspace: need 2*N*N+2*N, prefer 2*N*N+N+N*NB)
                        // (RWorkspace: 0)
                        c.zgeqrf(
                            m,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        c.zlacpy(b'L', m, n, Z::A(0), lda, Z::U(0), ldu)?;
                        // Generate Q in U
                        // (CWorkspace: need 2*N*N+N+M, prefer 2*N*N+N+M*NB)
                        // (RWorkspace: 0)
                        c.zungqr(
                            m,
                            m,
                            n,
                            Z::U(0),
                            ldu,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Copy R to WORK(IU), zeroing out below it
                        c.zlacpy(
                            b'U',
                            n,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(iu)?),
                            ldwrku,
                        )?;
                        c.zlaset(
                            b'L',
                            n - 1,
                            n - 1,
                            CZERO,
                            CZERO,
                            Z::W(zo(iu + 1)?),
                            ldwrku,
                        )?;
                        ie = 1;
                        itauq = itau;
                        itaup = itauq + n;
                        iwork = itaup + n;
                        // Bidiagonalize R in WORK(IU), copying result to
                        // WORK(IR)
                        // (CWorkspace: need   2*N*N+3*N,
                        // prefer 2*N*N+2*N+2*N*NB)
                        // (RWorkspace: need   N)
                        c.zgebrd(
                            n,
                            n,
                            Z::W(zo(iu)?),
                            ldwrku,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::W(zo(itauq)?),
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        c.zlacpy(
                            b'U',
                            n,
                            n,
                            Z::W(zo(iu)?),
                            ldwrku,
                            Z::W(zo(ir)?),
                            ldwrkr,
                        )?;
                        // Generate left bidiagonalizing vectors in WORK(IU)
                        // (CWorkspace: need 2*N*N+3*N, prefer 2*N*N+2*N+N*NB)
                        // (RWorkspace: 0)
                        c.zungbr(
                            b'Q',
                            n,
                            n,
                            n,
                            Z::W(zo(iu)?),
                            ldwrku,
                            Z::W(zo(itauq)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Generate right bidiagonalizing vectors in WORK(IR)
                        // (CWorkspace: need   2*N*N+3*N-1,
                        // prefer 2*N*N+2*N+(N-1)*NB)
                        // (RWorkspace: 0)
                        c.zungbr(
                            b'P',
                            n,
                            n,
                            n,
                            Z::W(zo(ir)?),
                            ldwrkr,
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        irwork = ie + n;
                        // Perform bidiagonal QR iteration, computing left
                        // singular vectors of R in WORK(IU) and computing
                        // right singular vectors of R in WORK(IR)
                        // (CWorkspace: need 2*N*N)
                        // (RWorkspace: need BDSPAC)
                        info = c.zbdsqr(
                            b'U',
                            n,
                            n,
                            n,
                            0,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::W(zo(ir)?),
                            ldwrkr,
                            Z::W(zo(iu)?),
                            ldwrku,
                            Z::Cdum,
                            1,
                            R::Rw(zo(irwork)?),
                        )?;
                        // Multiply Q in U by left singular vectors of R in
                        // WORK(IU), storing result in A
                        // (CWorkspace: need N*N)
                        // (RWorkspace: 0)
                        c.zgemm(
                            b'N',
                            b'N',
                            m,
                            n,
                            n,
                            CONE,
                            Z::U(0),
                            ldu,
                            Z::W(zo(iu)?),
                            ldwrku,
                            CZERO,
                            Z::A(0),
                            lda,
                        )?;
                        // Copy left singular vectors of A from A to U
                        c.zlacpy(b'F', m, n, Z::A(0), lda, Z::U(0), ldu)?;
                        // Copy right singular vectors of R from WORK(IR) to A
                        c.zlacpy(
                            b'F',
                            n,
                            n,
                            Z::W(zo(ir)?),
                            ldwrkr,
                            Z::A(0),
                            lda,
                        )?;
                    } else {
                        // Insufficient workspace for a fast algorithm
                        itau = 1;
                        iwork = itau + n;
                        // Compute A=Q*R, copying result to U
                        // (CWorkspace: need 2*N, prefer N+N*NB)
                        // (RWorkspace: 0)
                        c.zgeqrf(
                            m,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        c.zlacpy(b'L', m, n, Z::A(0), lda, Z::U(0), ldu)?;
                        // Generate Q in U
                        // (CWorkspace: need N+M, prefer N+M*NB)
                        // (RWorkspace: 0)
                        c.zungqr(
                            m,
                            m,
                            n,
                            Z::U(0),
                            ldu,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        ie = 1;
                        itauq = itau;
                        itaup = itauq + n;
                        iwork = itaup + n;
                        // Zero out below R in A
                        if n > 1 {
                            c.zlaset(
                                b'L',
                                n - 1,
                                n - 1,
                                CZERO,
                                CZERO,
                                Z::A(zi(2, 1, lda)?),
                                lda,
                            )?;
                        }
                        // Bidiagonalize R in A
                        // (CWorkspace: need 3*N, prefer 2*N+2*N*NB)
                        // (RWorkspace: need N)
                        c.zgebrd(
                            n,
                            n,
                            Z::A(0),
                            lda,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::W(zo(itauq)?),
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Multiply Q in U by left bidiagonalizing vectors
                        // in A
                        // (CWorkspace: need 2*N+M, prefer 2*N+M*NB)
                        // (RWorkspace: 0)
                        c.zunmbr(
                            b'Q',
                            b'R',
                            b'N',
                            m,
                            n,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(itauq)?),
                            Z::U(0),
                            ldu,
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Generate right bidiagonalizing vectors in A
                        // (CWorkspace: need 3*N-1, prefer 2*N+(N-1)*NB)
                        // (RWorkspace: 0)
                        c.zungbr(
                            b'P',
                            n,
                            n,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        irwork = ie + n;
                        // Perform bidiagonal QR iteration, computing left
                        // singular vectors of A in U and computing right
                        // singular vectors of A in A
                        // (CWorkspace: 0)
                        // (RWorkspace: need BDSPAC)
                        info = c.zbdsqr(
                            b'U',
                            n,
                            n,
                            m,
                            0,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::A(0),
                            lda,
                            Z::U(0),
                            ldu,
                            Z::Cdum,
                            1,
                            R::Rw(zo(irwork)?),
                        )?;
                    }
                } else if wntvas {
                    // Path 9 (M much larger than N, JOBU='A', JOBVT='S' (zgesvd.f:1882)
                    // or 'A')
                    // M left singular vectors to be computed in U and
                    // N right singular vectors to be computed in VT
                    if lwork >= n * n + imax(n + m, 3 * n) {
                        // Sufficient workspace for a fast algorithm
                        iu = 1;
                        if lwork >= wrkbl + lda * n {
                            // WORK(IU) is LDA by N
                            ldwrku = lda;
                        } else {
                            // WORK(IU) is N by N
                            ldwrku = n;
                        }
                        itau = iu + ldwrku * n;
                        iwork = itau + n;
                        // Compute A=Q*R, copying result to U
                        // (CWorkspace: need N*N+2*N, prefer N*N+N+N*NB)
                        // (RWorkspace: 0)
                        c.zgeqrf(
                            m,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        c.zlacpy(b'L', m, n, Z::A(0), lda, Z::U(0), ldu)?;
                        // Generate Q in U
                        // (CWorkspace: need N*N+N+M, prefer N*N+N+M*NB)
                        // (RWorkspace: 0)
                        c.zungqr(
                            m,
                            m,
                            n,
                            Z::U(0),
                            ldu,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Copy R to WORK(IU), zeroing out below it
                        c.zlacpy(
                            b'U',
                            n,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(iu)?),
                            ldwrku,
                        )?;
                        c.zlaset(
                            b'L',
                            n - 1,
                            n - 1,
                            CZERO,
                            CZERO,
                            Z::W(zo(iu + 1)?),
                            ldwrku,
                        )?;
                        ie = 1;
                        itauq = itau;
                        itaup = itauq + n;
                        iwork = itaup + n;
                        // Bidiagonalize R in WORK(IU), copying result to VT
                        // (CWorkspace: need N*N+3*N, prefer N*N+2*N+2*N*NB)
                        // (RWorkspace: need N)
                        c.zgebrd(
                            n,
                            n,
                            Z::W(zo(iu)?),
                            ldwrku,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::W(zo(itauq)?),
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        c.zlacpy(
                            b'U',
                            n,
                            n,
                            Z::W(zo(iu)?),
                            ldwrku,
                            Z::Vt(0),
                            ldvt,
                        )?;
                        // Generate left bidiagonalizing vectors in WORK(IU)
                        // (CWorkspace: need N*N+3*N, prefer N*N+2*N+N*NB)
                        // (RWorkspace: 0)
                        c.zungbr(
                            b'Q',
                            n,
                            n,
                            n,
                            Z::W(zo(iu)?),
                            ldwrku,
                            Z::W(zo(itauq)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Generate right bidiagonalizing vectors in VT
                        // (CWorkspace: need   N*N+3*N-1,
                        // prefer N*N+2*N+(N-1)*NB)
                        // (RWorkspace: need   0)
                        c.zungbr(
                            b'P',
                            n,
                            n,
                            n,
                            Z::Vt(0),
                            ldvt,
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        irwork = ie + n;
                        // Perform bidiagonal QR iteration, computing left
                        // singular vectors of R in WORK(IU) and computing
                        // right singular vectors of R in VT
                        // (CWorkspace: need N*N)
                        // (RWorkspace: need BDSPAC)
                        info = c.zbdsqr(
                            b'U',
                            n,
                            n,
                            n,
                            0,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::Vt(0),
                            ldvt,
                            Z::W(zo(iu)?),
                            ldwrku,
                            Z::Cdum,
                            1,
                            R::Rw(zo(irwork)?),
                        )?;
                        // Multiply Q in U by left singular vectors of R in
                        // WORK(IU), storing result in A
                        // (CWorkspace: need N*N)
                        // (RWorkspace: 0)
                        c.zgemm(
                            b'N',
                            b'N',
                            m,
                            n,
                            n,
                            CONE,
                            Z::U(0),
                            ldu,
                            Z::W(zo(iu)?),
                            ldwrku,
                            CZERO,
                            Z::A(0),
                            lda,
                        )?;
                        // Copy left singular vectors of A from A to U
                        c.zlacpy(b'F', m, n, Z::A(0), lda, Z::U(0), ldu)?;
                    } else {
                        // Insufficient workspace for a fast algorithm
                        itau = 1;
                        iwork = itau + n;
                        // Compute A=Q*R, copying result to U
                        // (CWorkspace: need 2*N, prefer N+N*NB)
                        // (RWorkspace: 0)
                        c.zgeqrf(
                            m,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        c.zlacpy(b'L', m, n, Z::A(0), lda, Z::U(0), ldu)?;
                        // Generate Q in U
                        // (CWorkspace: need N+M, prefer N+M*NB)
                        // (RWorkspace: 0)
                        c.zungqr(
                            m,
                            m,
                            n,
                            Z::U(0),
                            ldu,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Copy R from A to VT, zeroing out below it
                        c.zlacpy(b'U', n, n, Z::A(0), lda, Z::Vt(0), ldvt)?;
                        if n > 1 {
                            c.zlaset(
                                b'L',
                                n - 1,
                                n - 1,
                                CZERO,
                                CZERO,
                                Z::Vt(zi(2, 1, ldvt)?),
                                ldvt,
                            )?;
                        }
                        ie = 1;
                        itauq = itau;
                        itaup = itauq + n;
                        iwork = itaup + n;
                        // Bidiagonalize R in VT
                        // (CWorkspace: need 3*N, prefer 2*N+2*N*NB)
                        // (RWorkspace: need N)
                        c.zgebrd(
                            n,
                            n,
                            Z::Vt(0),
                            ldvt,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::W(zo(itauq)?),
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Multiply Q in U by left bidiagonalizing vectors
                        // in VT
                        // (CWorkspace: need 2*N+M, prefer 2*N+M*NB)
                        // (RWorkspace: 0)
                        c.zunmbr(
                            b'Q',
                            b'R',
                            b'N',
                            m,
                            n,
                            n,
                            Z::Vt(0),
                            ldvt,
                            Z::W(zo(itauq)?),
                            Z::U(0),
                            ldu,
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Generate right bidiagonalizing vectors in VT
                        // (CWorkspace: need 3*N-1, prefer 2*N+(N-1)*NB)
                        // (RWorkspace: 0)
                        c.zungbr(
                            b'P',
                            n,
                            n,
                            n,
                            Z::Vt(0),
                            ldvt,
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        irwork = ie + n;
                        // Perform bidiagonal QR iteration, computing left
                        // singular vectors of A in U and computing right
                        // singular vectors of A in VT
                        // (CWorkspace: 0)
                        // (RWorkspace: need BDSPAC)
                        info = c.zbdsqr(
                            b'U',
                            n,
                            n,
                            m,
                            0,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::Vt(0),
                            ldvt,
                            Z::U(0),
                            ldu,
                            Z::Cdum,
                            1,
                            R::Rw(zo(irwork)?),
                        )?;
                    }
                }
            }
        } else {
            // M .LT. MNTHR
            // Path 10 (M at least N, but not much larger) (zgesvd.f:2060)
            // Reduce to bidiagonal form without QR decomposition
            ie = 1;
            itauq = 1;
            itaup = itauq + n;
            iwork = itaup + n;
            // Bidiagonalize A
            // (CWorkspace: need 2*N+M, prefer 2*N+(M+N)*NB)
            // (RWorkspace: need N)
            c.zgebrd(
                m,
                n,
                Z::A(0),
                lda,
                R::S(0),
                R::Rw(zo(ie)?),
                Z::W(zo(itauq)?),
                Z::W(zo(itaup)?),
                Z::W(zo(iwork)?),
                lwork - iwork + 1,
            )?;
            if wntuas {
                // If left singular vectors desired in U, copy result to U
                // and generate left bidiagonalizing vectors in U
                // (CWorkspace: need 2*N+NCU, prefer 2*N+NCU*NB)
                // (RWorkspace: 0)
                c.zlacpy(b'L', m, n, Z::A(0), lda, Z::U(0), ldu)?;
                if wntus {
                    ncu = n;
                }
                if wntua {
                    ncu = m;
                }
                c.zungbr(
                    b'Q',
                    m,
                    ncu,
                    n,
                    Z::U(0),
                    ldu,
                    Z::W(zo(itauq)?),
                    Z::W(zo(iwork)?),
                    lwork - iwork + 1,
                )?;
            }
            if wntvas {
                // If right singular vectors desired in VT, copy result to
                // VT and generate right bidiagonalizing vectors in VT
                // (CWorkspace: need 3*N-1, prefer 2*N+(N-1)*NB)
                // (RWorkspace: 0)
                c.zlacpy(b'U', n, n, Z::A(0), lda, Z::Vt(0), ldvt)?;
                c.zungbr(
                    b'P',
                    n,
                    n,
                    n,
                    Z::Vt(0),
                    ldvt,
                    Z::W(zo(itaup)?),
                    Z::W(zo(iwork)?),
                    lwork - iwork + 1,
                )?;
            }
            if wntuo {
                // If left singular vectors desired in A, generate left
                // bidiagonalizing vectors in A
                // (CWorkspace: need 3*N, prefer 2*N+N*NB)
                // (RWorkspace: 0)
                c.zungbr(
                    b'Q',
                    m,
                    n,
                    n,
                    Z::A(0),
                    lda,
                    Z::W(zo(itauq)?),
                    Z::W(zo(iwork)?),
                    lwork - iwork + 1,
                )?;
            }
            if wntvo {
                // If right singular vectors desired in A, generate right
                // bidiagonalizing vectors in A
                // (CWorkspace: need 3*N-1, prefer 2*N+(N-1)*NB)
                // (RWorkspace: 0)
                c.zungbr(
                    b'P',
                    n,
                    n,
                    n,
                    Z::A(0),
                    lda,
                    Z::W(zo(itaup)?),
                    Z::W(zo(iwork)?),
                    lwork - iwork + 1,
                )?;
            }
            irwork = ie + n;
            if wntuas || wntuo {
                nru = m;
            }
            if wntun {
                nru = 0;
            }
            if wntvas || wntvo {
                ncvt = n;
            }
            if wntvn {
                ncvt = 0;
            }
            if (!wntuo) && (!wntvo) {
                // Perform bidiagonal QR iteration, if desired, computing
                // left singular vectors in U and computing right singular
                // vectors in VT
                // (CWorkspace: 0)
                // (RWorkspace: need BDSPAC)
                info = c.zbdsqr(
                    b'U',
                    n,
                    ncvt,
                    nru,
                    0,
                    R::S(0),
                    R::Rw(zo(ie)?),
                    Z::Vt(0),
                    ldvt,
                    Z::U(0),
                    ldu,
                    Z::Cdum,
                    1,
                    R::Rw(zo(irwork)?),
                )?;
            } else if (!wntuo) && wntvo {
                // Perform bidiagonal QR iteration, if desired, computing
                // left singular vectors in U and computing right singular
                // vectors in A
                // (CWorkspace: 0)
                // (RWorkspace: need BDSPAC)
                info = c.zbdsqr(
                    b'U',
                    n,
                    ncvt,
                    nru,
                    0,
                    R::S(0),
                    R::Rw(zo(ie)?),
                    Z::A(0),
                    lda,
                    Z::U(0),
                    ldu,
                    Z::Cdum,
                    1,
                    R::Rw(zo(irwork)?),
                )?;
            } else {
                // Perform bidiagonal QR iteration, if desired, computing
                // left singular vectors in A and computing right singular
                // vectors in VT
                // (CWorkspace: 0)
                // (RWorkspace: need BDSPAC)
                info = c.zbdsqr(
                    b'U',
                    n,
                    ncvt,
                    nru,
                    0,
                    R::S(0),
                    R::Rw(zo(ie)?),
                    Z::Vt(0),
                    ldvt,
                    Z::A(0),
                    lda,
                    Z::Cdum,
                    1,
                    R::Rw(zo(irwork)?),
                )?;
            }
        }
    } else {
        // A has more columns than rows. If A has sufficiently more
        // columns than rows, first reduce using the LQ decomposition (if
        // sufficient workspace available)
        if n >= mnthr {
            if wntvn {
                // Path 1t(N much larger than M, JOBVT='N') (zgesvd.f:2177)
                // No right singular vectors to be computed
                itau = 1;
                iwork = itau + m;
                // Compute A=L*Q
                // (CWorkspace: need 2*M, prefer M+M*NB)
                // (RWorkspace: 0)
                c.zgelqf(
                    m,
                    n,
                    Z::A(0),
                    lda,
                    Z::W(zo(itau)?),
                    Z::W(zo(iwork)?),
                    lwork - iwork + 1,
                )?;
                // Zero out above L
                c.zlaset(
                    b'U',
                    m - 1,
                    m - 1,
                    CZERO,
                    CZERO,
                    Z::A(zi(1, 2, lda)?),
                    lda,
                )?;
                ie = 1;
                itauq = 1;
                itaup = itauq + m;
                iwork = itaup + m;
                // Bidiagonalize L in A
                // (CWorkspace: need 3*M, prefer 2*M+2*M*NB)
                // (RWorkspace: need M)
                c.zgebrd(
                    m,
                    m,
                    Z::A(0),
                    lda,
                    R::S(0),
                    R::Rw(zo(ie)?),
                    Z::W(zo(itauq)?),
                    Z::W(zo(itaup)?),
                    Z::W(zo(iwork)?),
                    lwork - iwork + 1,
                )?;
                if wntuo || wntuas {
                    // If left singular vectors desired, generate Q
                    // (CWorkspace: need 3*M, prefer 2*M+M*NB)
                    // (RWorkspace: 0)
                    c.zungbr(
                        b'Q',
                        m,
                        m,
                        m,
                        Z::A(0),
                        lda,
                        Z::W(zo(itauq)?),
                        Z::W(zo(iwork)?),
                        lwork - iwork + 1,
                    )?;
                }
                irwork = ie + m;
                nru = 0;
                if wntuo || wntuas {
                    nru = m;
                }
                // Perform bidiagonal QR iteration, computing left singular
                // vectors of A in A if desired
                // (CWorkspace: 0)
                // (RWorkspace: need BDSPAC)
                info = c.zbdsqr(
                    b'U',
                    m,
                    0,
                    nru,
                    0,
                    R::S(0),
                    R::Rw(zo(ie)?),
                    Z::Cdum,
                    1,
                    Z::A(0),
                    lda,
                    Z::Cdum,
                    1,
                    R::Rw(zo(irwork)?),
                )?;
                // If left singular vectors desired in U, copy them there
                if wntuas {
                    c.zlacpy(b'F', m, m, Z::A(0), lda, Z::U(0), ldu)?;
                }
            } else if wntvo && wntun {
                // Path 2t(N much larger than M, JOBU='N', JOBVT='O') (zgesvd.f:2235)
                // M right singular vectors to be overwritten on A and
                // no left singular vectors to be computed
                if lwork >= m * m + 3 * m {
                    // Sufficient workspace for a fast algorithm
                    ir = 1;
                    if lwork >= imax(wrkbl, lda * n) + lda * m {
                        // WORK(IU) is LDA by N and WORK(IR) is LDA by M
                        ldwrku = lda;
                        chunk = n;
                        ldwrkr = lda;
                    } else if lwork >= imax(wrkbl, lda * n) + m * m {
                        // WORK(IU) is LDA by N and WORK(IR) is M by M
                        ldwrku = lda;
                        chunk = n;
                        ldwrkr = m;
                    } else {
                        // WORK(IU) is M by CHUNK and WORK(IR) is M by M
                        ldwrku = m;
                        chunk = (lwork - m * m) / m;
                        ldwrkr = m;
                    }
                    itau = ir + ldwrkr * m;
                    iwork = itau + m;
                    // Compute A=L*Q
                    // (CWorkspace: need M*M+2*M, prefer M*M+M+M*NB)
                    // (RWorkspace: 0)
                    c.zgelqf(
                        m,
                        n,
                        Z::A(0),
                        lda,
                        Z::W(zo(itau)?),
                        Z::W(zo(iwork)?),
                        lwork - iwork + 1,
                    )?;
                    // Copy L to WORK(IR) and zero out above it
                    c.zlacpy(b'L', m, m, Z::A(0), lda, Z::W(zo(ir)?), ldwrkr)?;
                    c.zlaset(
                        b'U',
                        m - 1,
                        m - 1,
                        CZERO,
                        CZERO,
                        Z::W(zo(ir + ldwrkr)?),
                        ldwrkr,
                    )?;
                    // Generate Q in A
                    // (CWorkspace: need M*M+2*M, prefer M*M+M+M*NB)
                    // (RWorkspace: 0)
                    c.zunglq(
                        m,
                        n,
                        m,
                        Z::A(0),
                        lda,
                        Z::W(zo(itau)?),
                        Z::W(zo(iwork)?),
                        lwork - iwork + 1,
                    )?;
                    ie = 1;
                    itauq = itau;
                    itaup = itauq + m;
                    iwork = itaup + m;
                    // Bidiagonalize L in WORK(IR)
                    // (CWorkspace: need M*M+3*M, prefer M*M+2*M+2*M*NB)
                    // (RWorkspace: need M)
                    c.zgebrd(
                        m,
                        m,
                        Z::W(zo(ir)?),
                        ldwrkr,
                        R::S(0),
                        R::Rw(zo(ie)?),
                        Z::W(zo(itauq)?),
                        Z::W(zo(itaup)?),
                        Z::W(zo(iwork)?),
                        lwork - iwork + 1,
                    )?;
                    // Generate right vectors bidiagonalizing L
                    // (CWorkspace: need M*M+3*M-1, prefer M*M+2*M+(M-1)*NB)
                    // (RWorkspace: 0)
                    c.zungbr(
                        b'P',
                        m,
                        m,
                        m,
                        Z::W(zo(ir)?),
                        ldwrkr,
                        Z::W(zo(itaup)?),
                        Z::W(zo(iwork)?),
                        lwork - iwork + 1,
                    )?;
                    irwork = ie + m;
                    // Perform bidiagonal QR iteration, computing right
                    // singular vectors of L in WORK(IR)
                    // (CWorkspace: need M*M)
                    // (RWorkspace: need BDSPAC)
                    info = c.zbdsqr(
                        b'U',
                        m,
                        m,
                        0,
                        0,
                        R::S(0),
                        R::Rw(zo(ie)?),
                        Z::W(zo(ir)?),
                        ldwrkr,
                        Z::Cdum,
                        1,
                        Z::Cdum,
                        1,
                        R::Rw(zo(irwork)?),
                    )?;
                    iu = itauq;
                    // Multiply right singular vectors of L in WORK(IR) by Q
                    // in A, storing result in WORK(IU) and copying to A
                    // (CWorkspace: need M*M+M, prefer M*M+M*N)
                    // (RWorkspace: 0)
                    {
                        let (s0, e0, st) = (1, n, chunk);
                        i = s0;
                        let mut trip = (e0 - s0 + st) / st;
                        while trip > 0 {
                            blk = imin(n - i + 1, chunk);
                            c.zgemm(
                                b'N',
                                b'N',
                                m,
                                blk,
                                m,
                                CONE,
                                Z::W(zo(ir)?),
                                ldwrkr,
                                Z::A(zi(1, i, lda)?),
                                lda,
                                CZERO,
                                Z::W(zo(iu)?),
                                ldwrku,
                            )?;
                            c.zlacpy(
                                b'F',
                                m,
                                blk,
                                Z::W(zo(iu)?),
                                ldwrku,
                                Z::A(zi(1, i, lda)?),
                                lda,
                            )?;
                            i += st;
                            trip -= 1;
                        }
                    }
                } else {
                    // Insufficient workspace for a fast algorithm
                    ie = 1;
                    itauq = 1;
                    itaup = itauq + m;
                    iwork = itaup + m;
                    // Bidiagonalize A
                    // (CWorkspace: need 2*M+N, prefer 2*M+(M+N)*NB)
                    // (RWorkspace: need M)
                    c.zgebrd(
                        m,
                        n,
                        Z::A(0),
                        lda,
                        R::S(0),
                        R::Rw(zo(ie)?),
                        Z::W(zo(itauq)?),
                        Z::W(zo(itaup)?),
                        Z::W(zo(iwork)?),
                        lwork - iwork + 1,
                    )?;
                    // Generate right vectors bidiagonalizing A
                    // (CWorkspace: need 3*M, prefer 2*M+M*NB)
                    // (RWorkspace: 0)
                    c.zungbr(
                        b'P',
                        m,
                        n,
                        m,
                        Z::A(0),
                        lda,
                        Z::W(zo(itaup)?),
                        Z::W(zo(iwork)?),
                        lwork - iwork + 1,
                    )?;
                    irwork = ie + m;
                    // Perform bidiagonal QR iteration, computing right
                    // singular vectors of A in A
                    // (CWorkspace: 0)
                    // (RWorkspace: need BDSPAC)
                    info = c.zbdsqr(
                        b'L',
                        m,
                        n,
                        0,
                        0,
                        R::S(0),
                        R::Rw(zo(ie)?),
                        Z::A(0),
                        lda,
                        Z::Cdum,
                        1,
                        Z::Cdum,
                        1,
                        R::Rw(zo(irwork)?),
                    )?;
                }
            } else if wntvo && wntuas {
                // Path 3t(N much larger than M, JOBU='S' or 'A', JOBVT='O') (zgesvd.f:2371)
                // M right singular vectors to be overwritten on A and
                // M left singular vectors to be computed in U
                if lwork >= m * m + 3 * m {
                    // Sufficient workspace for a fast algorithm
                    ir = 1;
                    if lwork >= imax(wrkbl, lda * n) + lda * m {
                        // WORK(IU) is LDA by N and WORK(IR) is LDA by M
                        ldwrku = lda;
                        chunk = n;
                        ldwrkr = lda;
                    } else if lwork >= imax(wrkbl, lda * n) + m * m {
                        // WORK(IU) is LDA by N and WORK(IR) is M by M
                        ldwrku = lda;
                        chunk = n;
                        ldwrkr = m;
                    } else {
                        // WORK(IU) is M by CHUNK and WORK(IR) is M by M
                        ldwrku = m;
                        chunk = (lwork - m * m) / m;
                        ldwrkr = m;
                    }
                    itau = ir + ldwrkr * m;
                    iwork = itau + m;
                    // Compute A=L*Q
                    // (CWorkspace: need M*M+2*M, prefer M*M+M+M*NB)
                    // (RWorkspace: 0)
                    c.zgelqf(
                        m,
                        n,
                        Z::A(0),
                        lda,
                        Z::W(zo(itau)?),
                        Z::W(zo(iwork)?),
                        lwork - iwork + 1,
                    )?;
                    // Copy L to U, zeroing about above it
                    c.zlacpy(b'L', m, m, Z::A(0), lda, Z::U(0), ldu)?;
                    c.zlaset(
                        b'U',
                        m - 1,
                        m - 1,
                        CZERO,
                        CZERO,
                        Z::U(zi(1, 2, ldu)?),
                        ldu,
                    )?;
                    // Generate Q in A
                    // (CWorkspace: need M*M+2*M, prefer M*M+M+M*NB)
                    // (RWorkspace: 0)
                    c.zunglq(
                        m,
                        n,
                        m,
                        Z::A(0),
                        lda,
                        Z::W(zo(itau)?),
                        Z::W(zo(iwork)?),
                        lwork - iwork + 1,
                    )?;
                    ie = 1;
                    itauq = itau;
                    itaup = itauq + m;
                    iwork = itaup + m;
                    // Bidiagonalize L in U, copying result to WORK(IR)
                    // (CWorkspace: need M*M+3*M, prefer M*M+2*M+2*M*NB)
                    // (RWorkspace: need M)
                    c.zgebrd(
                        m,
                        m,
                        Z::U(0),
                        ldu,
                        R::S(0),
                        R::Rw(zo(ie)?),
                        Z::W(zo(itauq)?),
                        Z::W(zo(itaup)?),
                        Z::W(zo(iwork)?),
                        lwork - iwork + 1,
                    )?;
                    c.zlacpy(b'U', m, m, Z::U(0), ldu, Z::W(zo(ir)?), ldwrkr)?;
                    // Generate right vectors bidiagonalizing L in WORK(IR)
                    // (CWorkspace: need M*M+3*M-1, prefer M*M+2*M+(M-1)*NB)
                    // (RWorkspace: 0)
                    c.zungbr(
                        b'P',
                        m,
                        m,
                        m,
                        Z::W(zo(ir)?),
                        ldwrkr,
                        Z::W(zo(itaup)?),
                        Z::W(zo(iwork)?),
                        lwork - iwork + 1,
                    )?;
                    // Generate left vectors bidiagonalizing L in U
                    // (CWorkspace: need M*M+3*M, prefer M*M+2*M+M*NB)
                    // (RWorkspace: 0)
                    c.zungbr(
                        b'Q',
                        m,
                        m,
                        m,
                        Z::U(0),
                        ldu,
                        Z::W(zo(itauq)?),
                        Z::W(zo(iwork)?),
                        lwork - iwork + 1,
                    )?;
                    irwork = ie + m;
                    // Perform bidiagonal QR iteration, computing left
                    // singular vectors of L in U, and computing right
                    // singular vectors of L in WORK(IR)
                    // (CWorkspace: need M*M)
                    // (RWorkspace: need BDSPAC)
                    info = c.zbdsqr(
                        b'U',
                        m,
                        m,
                        m,
                        0,
                        R::S(0),
                        R::Rw(zo(ie)?),
                        Z::W(zo(ir)?),
                        ldwrkr,
                        Z::U(0),
                        ldu,
                        Z::Cdum,
                        1,
                        R::Rw(zo(irwork)?),
                    )?;
                    iu = itauq;
                    // Multiply right singular vectors of L in WORK(IR) by Q
                    // in A, storing result in WORK(IU) and copying to A
                    // (CWorkspace: need M*M+M, prefer M*M+M*N))
                    // (RWorkspace: 0)
                    {
                        let (s0, e0, st) = (1, n, chunk);
                        i = s0;
                        let mut trip = (e0 - s0 + st) / st;
                        while trip > 0 {
                            blk = imin(n - i + 1, chunk);
                            c.zgemm(
                                b'N',
                                b'N',
                                m,
                                blk,
                                m,
                                CONE,
                                Z::W(zo(ir)?),
                                ldwrkr,
                                Z::A(zi(1, i, lda)?),
                                lda,
                                CZERO,
                                Z::W(zo(iu)?),
                                ldwrku,
                            )?;
                            c.zlacpy(
                                b'F',
                                m,
                                blk,
                                Z::W(zo(iu)?),
                                ldwrku,
                                Z::A(zi(1, i, lda)?),
                                lda,
                            )?;
                            i += st;
                            trip -= 1;
                        }
                    }
                } else {
                    // Insufficient workspace for a fast algorithm
                    itau = 1;
                    iwork = itau + m;
                    // Compute A=L*Q
                    // (CWorkspace: need 2*M, prefer M+M*NB)
                    // (RWorkspace: 0)
                    c.zgelqf(
                        m,
                        n,
                        Z::A(0),
                        lda,
                        Z::W(zo(itau)?),
                        Z::W(zo(iwork)?),
                        lwork - iwork + 1,
                    )?;
                    // Copy L to U, zeroing out above it
                    c.zlacpy(b'L', m, m, Z::A(0), lda, Z::U(0), ldu)?;
                    c.zlaset(
                        b'U',
                        m - 1,
                        m - 1,
                        CZERO,
                        CZERO,
                        Z::U(zi(1, 2, ldu)?),
                        ldu,
                    )?;
                    // Generate Q in A
                    // (CWorkspace: need 2*M, prefer M+M*NB)
                    // (RWorkspace: 0)
                    c.zunglq(
                        m,
                        n,
                        m,
                        Z::A(0),
                        lda,
                        Z::W(zo(itau)?),
                        Z::W(zo(iwork)?),
                        lwork - iwork + 1,
                    )?;
                    ie = 1;
                    itauq = itau;
                    itaup = itauq + m;
                    iwork = itaup + m;
                    // Bidiagonalize L in U
                    // (CWorkspace: need 3*M, prefer 2*M+2*M*NB)
                    // (RWorkspace: need M)
                    c.zgebrd(
                        m,
                        m,
                        Z::U(0),
                        ldu,
                        R::S(0),
                        R::Rw(zo(ie)?),
                        Z::W(zo(itauq)?),
                        Z::W(zo(itaup)?),
                        Z::W(zo(iwork)?),
                        lwork - iwork + 1,
                    )?;
                    // Multiply right vectors bidiagonalizing L by Q in A
                    // (CWorkspace: need 2*M+N, prefer 2*M+N*NB)
                    // (RWorkspace: 0)
                    c.zunmbr(
                        b'P',
                        b'L',
                        b'C',
                        m,
                        n,
                        m,
                        Z::U(0),
                        ldu,
                        Z::W(zo(itaup)?),
                        Z::A(0),
                        lda,
                        Z::W(zo(iwork)?),
                        lwork - iwork + 1,
                    )?;
                    // Generate left vectors bidiagonalizing L in U
                    // (CWorkspace: need 3*M, prefer 2*M+M*NB)
                    // (RWorkspace: 0)
                    c.zungbr(
                        b'Q',
                        m,
                        m,
                        m,
                        Z::U(0),
                        ldu,
                        Z::W(zo(itauq)?),
                        Z::W(zo(iwork)?),
                        lwork - iwork + 1,
                    )?;
                    irwork = ie + m;
                    // Perform bidiagonal QR iteration, computing left
                    // singular vectors of A in U and computing right
                    // singular vectors of A in A
                    // (CWorkspace: 0)
                    // (RWorkspace: need BDSPAC)
                    info = c.zbdsqr(
                        b'U',
                        m,
                        n,
                        m,
                        0,
                        R::S(0),
                        R::Rw(zo(ie)?),
                        Z::A(0),
                        lda,
                        Z::U(0),
                        ldu,
                        Z::Cdum,
                        1,
                        R::Rw(zo(irwork)?),
                    )?;
                }
            } else if wntvs {
                if wntun {
                    // Path 4t(N much larger than M, JOBU='N', JOBVT='S') (zgesvd.f:2549)
                    // M right singular vectors to be computed in VT and
                    // no left singular vectors to be computed
                    if lwork >= m * m + 3 * m {
                        // Sufficient workspace for a fast algorithm
                        ir = 1;
                        if lwork >= wrkbl + lda * m {
                            // WORK(IR) is LDA by M
                            ldwrkr = lda;
                        } else {
                            // WORK(IR) is M by M
                            ldwrkr = m;
                        }
                        itau = ir + ldwrkr * m;
                        iwork = itau + m;
                        // Compute A=L*Q
                        // (CWorkspace: need M*M+2*M, prefer M*M+M+M*NB)
                        // (RWorkspace: 0)
                        c.zgelqf(
                            m,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Copy L to WORK(IR), zeroing out above it
                        c.zlacpy(
                            b'L',
                            m,
                            m,
                            Z::A(0),
                            lda,
                            Z::W(zo(ir)?),
                            ldwrkr,
                        )?;
                        c.zlaset(
                            b'U',
                            m - 1,
                            m - 1,
                            CZERO,
                            CZERO,
                            Z::W(zo(ir + ldwrkr)?),
                            ldwrkr,
                        )?;
                        // Generate Q in A
                        // (CWorkspace: need M*M+2*M, prefer M*M+M+M*NB)
                        // (RWorkspace: 0)
                        c.zunglq(
                            m,
                            n,
                            m,
                            Z::A(0),
                            lda,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        ie = 1;
                        itauq = itau;
                        itaup = itauq + m;
                        iwork = itaup + m;
                        // Bidiagonalize L in WORK(IR)
                        // (CWorkspace: need M*M+3*M, prefer M*M+2*M+2*M*NB)
                        // (RWorkspace: need M)
                        c.zgebrd(
                            m,
                            m,
                            Z::W(zo(ir)?),
                            ldwrkr,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::W(zo(itauq)?),
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Generate right vectors bidiagonalizing L in
                        // WORK(IR)
                        // (CWorkspace: need M*M+3*M, prefer M*M+2*M+(M-1)*NB)
                        // (RWorkspace: 0)
                        c.zungbr(
                            b'P',
                            m,
                            m,
                            m,
                            Z::W(zo(ir)?),
                            ldwrkr,
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        irwork = ie + m;
                        // Perform bidiagonal QR iteration, computing right
                        // singular vectors of L in WORK(IR)
                        // (CWorkspace: need M*M)
                        // (RWorkspace: need BDSPAC)
                        info = c.zbdsqr(
                            b'U',
                            m,
                            m,
                            0,
                            0,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::W(zo(ir)?),
                            ldwrkr,
                            Z::Cdum,
                            1,
                            Z::Cdum,
                            1,
                            R::Rw(zo(irwork)?),
                        )?;
                        // Multiply right singular vectors of L in WORK(IR) by
                        // Q in A, storing result in VT
                        // (CWorkspace: need M*M)
                        // (RWorkspace: 0)
                        c.zgemm(
                            b'N',
                            b'N',
                            m,
                            n,
                            m,
                            CONE,
                            Z::W(zo(ir)?),
                            ldwrkr,
                            Z::A(0),
                            lda,
                            CZERO,
                            Z::Vt(0),
                            ldvt,
                        )?;
                    } else {
                        // Insufficient workspace for a fast algorithm
                        itau = 1;
                        iwork = itau + m;
                        // Compute A=L*Q
                        // (CWorkspace: need 2*M, prefer M+M*NB)
                        // (RWorkspace: 0)
                        c.zgelqf(
                            m,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Copy result to VT
                        c.zlacpy(b'U', m, n, Z::A(0), lda, Z::Vt(0), ldvt)?;
                        // Generate Q in VT
                        // (CWorkspace: need 2*M, prefer M+M*NB)
                        // (RWorkspace: 0)
                        c.zunglq(
                            m,
                            n,
                            m,
                            Z::Vt(0),
                            ldvt,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        ie = 1;
                        itauq = itau;
                        itaup = itauq + m;
                        iwork = itaup + m;
                        // Zero out above L in A
                        c.zlaset(
                            b'U',
                            m - 1,
                            m - 1,
                            CZERO,
                            CZERO,
                            Z::A(zi(1, 2, lda)?),
                            lda,
                        )?;
                        // Bidiagonalize L in A
                        // (CWorkspace: need 3*M, prefer 2*M+2*M*NB)
                        // (RWorkspace: need M)
                        c.zgebrd(
                            m,
                            m,
                            Z::A(0),
                            lda,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::W(zo(itauq)?),
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Multiply right vectors bidiagonalizing L by Q in VT
                        // (CWorkspace: need 2*M+N, prefer 2*M+N*NB)
                        // (RWorkspace: 0)
                        c.zunmbr(
                            b'P',
                            b'L',
                            b'C',
                            m,
                            n,
                            m,
                            Z::A(0),
                            lda,
                            Z::W(zo(itaup)?),
                            Z::Vt(0),
                            ldvt,
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        irwork = ie + m;
                        // Perform bidiagonal QR iteration, computing right
                        // singular vectors of A in VT
                        // (CWorkspace: 0)
                        // (RWorkspace: need BDSPAC)
                        info = c.zbdsqr(
                            b'U',
                            m,
                            n,
                            0,
                            0,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::Vt(0),
                            ldvt,
                            Z::Cdum,
                            1,
                            Z::Cdum,
                            1,
                            R::Rw(zo(irwork)?),
                        )?;
                    }
                } else if wntuo {
                    // Path 5t(N much larger than M, JOBU='O', JOBVT='S') (zgesvd.f:2697)
                    // M right singular vectors to be computed in VT and
                    // M left singular vectors to be overwritten on A
                    if lwork >= 2 * m * m + 3 * m {
                        // Sufficient workspace for a fast algorithm
                        iu = 1;
                        if lwork >= wrkbl + 2 * lda * m {
                            // WORK(IU) is LDA by M and WORK(IR) is LDA by M
                            ldwrku = lda;
                            ir = iu + ldwrku * m;
                            ldwrkr = lda;
                        } else if lwork >= wrkbl + (lda + m) * m {
                            // WORK(IU) is LDA by M and WORK(IR) is M by M
                            ldwrku = lda;
                            ir = iu + ldwrku * m;
                            ldwrkr = m;
                        } else {
                            // WORK(IU) is M by M and WORK(IR) is M by M
                            ldwrku = m;
                            ir = iu + ldwrku * m;
                            ldwrkr = m;
                        }
                        itau = ir + ldwrkr * m;
                        iwork = itau + m;
                        // Compute A=L*Q
                        // (CWorkspace: need 2*M*M+2*M, prefer 2*M*M+M+M*NB)
                        // (RWorkspace: 0)
                        c.zgelqf(
                            m,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Copy L to WORK(IU), zeroing out below it
                        c.zlacpy(
                            b'L',
                            m,
                            m,
                            Z::A(0),
                            lda,
                            Z::W(zo(iu)?),
                            ldwrku,
                        )?;
                        c.zlaset(
                            b'U',
                            m - 1,
                            m - 1,
                            CZERO,
                            CZERO,
                            Z::W(zo(iu + ldwrku)?),
                            ldwrku,
                        )?;
                        // Generate Q in A
                        // (CWorkspace: need 2*M*M+2*M, prefer 2*M*M+M+M*NB)
                        // (RWorkspace: 0)
                        c.zunglq(
                            m,
                            n,
                            m,
                            Z::A(0),
                            lda,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        ie = 1;
                        itauq = itau;
                        itaup = itauq + m;
                        iwork = itaup + m;
                        // Bidiagonalize L in WORK(IU), copying result to
                        // WORK(IR)
                        // (CWorkspace: need   2*M*M+3*M,
                        // prefer 2*M*M+2*M+2*M*NB)
                        // (RWorkspace: need   M)
                        c.zgebrd(
                            m,
                            m,
                            Z::W(zo(iu)?),
                            ldwrku,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::W(zo(itauq)?),
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        c.zlacpy(
                            b'L',
                            m,
                            m,
                            Z::W(zo(iu)?),
                            ldwrku,
                            Z::W(zo(ir)?),
                            ldwrkr,
                        )?;
                        // Generate right bidiagonalizing vectors in WORK(IU)
                        // (CWorkspace: need   2*M*M+3*M-1,
                        // prefer 2*M*M+2*M+(M-1)*NB)
                        // (RWorkspace: 0)
                        c.zungbr(
                            b'P',
                            m,
                            m,
                            m,
                            Z::W(zo(iu)?),
                            ldwrku,
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Generate left bidiagonalizing vectors in WORK(IR)
                        // (CWorkspace: need 2*M*M+3*M, prefer 2*M*M+2*M+M*NB)
                        // (RWorkspace: 0)
                        c.zungbr(
                            b'Q',
                            m,
                            m,
                            m,
                            Z::W(zo(ir)?),
                            ldwrkr,
                            Z::W(zo(itauq)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        irwork = ie + m;
                        // Perform bidiagonal QR iteration, computing left
                        // singular vectors of L in WORK(IR) and computing
                        // right singular vectors of L in WORK(IU)
                        // (CWorkspace: need 2*M*M)
                        // (RWorkspace: need BDSPAC)
                        info = c.zbdsqr(
                            b'U',
                            m,
                            m,
                            m,
                            0,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::W(zo(iu)?),
                            ldwrku,
                            Z::W(zo(ir)?),
                            ldwrkr,
                            Z::Cdum,
                            1,
                            R::Rw(zo(irwork)?),
                        )?;
                        // Multiply right singular vectors of L in WORK(IU) by
                        // Q in A, storing result in VT
                        // (CWorkspace: need M*M)
                        // (RWorkspace: 0)
                        c.zgemm(
                            b'N',
                            b'N',
                            m,
                            n,
                            m,
                            CONE,
                            Z::W(zo(iu)?),
                            ldwrku,
                            Z::A(0),
                            lda,
                            CZERO,
                            Z::Vt(0),
                            ldvt,
                        )?;
                        // Copy left singular vectors of L to A
                        // (CWorkspace: need M*M)
                        // (RWorkspace: 0)
                        c.zlacpy(
                            b'F',
                            m,
                            m,
                            Z::W(zo(ir)?),
                            ldwrkr,
                            Z::A(0),
                            lda,
                        )?;
                    } else {
                        // Insufficient workspace for a fast algorithm
                        itau = 1;
                        iwork = itau + m;
                        // Compute A=L*Q, copying result to VT
                        // (CWorkspace: need 2*M, prefer M+M*NB)
                        // (RWorkspace: 0)
                        c.zgelqf(
                            m,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        c.zlacpy(b'U', m, n, Z::A(0), lda, Z::Vt(0), ldvt)?;
                        // Generate Q in VT
                        // (CWorkspace: need 2*M, prefer M+M*NB)
                        // (RWorkspace: 0)
                        c.zunglq(
                            m,
                            n,
                            m,
                            Z::Vt(0),
                            ldvt,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        ie = 1;
                        itauq = itau;
                        itaup = itauq + m;
                        iwork = itaup + m;
                        // Zero out above L in A
                        c.zlaset(
                            b'U',
                            m - 1,
                            m - 1,
                            CZERO,
                            CZERO,
                            Z::A(zi(1, 2, lda)?),
                            lda,
                        )?;
                        // Bidiagonalize L in A
                        // (CWorkspace: need 3*M, prefer 2*M+2*M*NB)
                        // (RWorkspace: need M)
                        c.zgebrd(
                            m,
                            m,
                            Z::A(0),
                            lda,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::W(zo(itauq)?),
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Multiply right vectors bidiagonalizing L by Q in VT
                        // (CWorkspace: need 2*M+N, prefer 2*M+N*NB)
                        // (RWorkspace: 0)
                        c.zunmbr(
                            b'P',
                            b'L',
                            b'C',
                            m,
                            n,
                            m,
                            Z::A(0),
                            lda,
                            Z::W(zo(itaup)?),
                            Z::Vt(0),
                            ldvt,
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Generate left bidiagonalizing vectors of L in A
                        // (CWorkspace: need 3*M, prefer 2*M+M*NB)
                        // (RWorkspace: 0)
                        c.zungbr(
                            b'Q',
                            m,
                            m,
                            m,
                            Z::A(0),
                            lda,
                            Z::W(zo(itauq)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        irwork = ie + m;
                        // Perform bidiagonal QR iteration, computing left
                        // singular vectors of A in A and computing right
                        // singular vectors of A in VT
                        // (CWorkspace: 0)
                        // (RWorkspace: need BDSPAC)
                        info = c.zbdsqr(
                            b'U',
                            m,
                            n,
                            m,
                            0,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::Vt(0),
                            ldvt,
                            Z::A(0),
                            lda,
                            Z::Cdum,
                            1,
                            R::Rw(zo(irwork)?),
                        )?;
                    }
                } else if wntuas {
                    // Path 6t(N much larger than M, JOBU='S' or 'A', (zgesvd.f:2882)
                    // JOBVT='S')
                    // M right singular vectors to be computed in VT and
                    // M left singular vectors to be computed in U
                    if lwork >= m * m + 3 * m {
                        // Sufficient workspace for a fast algorithm
                        iu = 1;
                        if lwork >= wrkbl + lda * m {
                            // WORK(IU) is LDA by N
                            ldwrku = lda;
                        } else {
                            // WORK(IU) is LDA by M
                            ldwrku = m;
                        }
                        itau = iu + ldwrku * m;
                        iwork = itau + m;
                        // Compute A=L*Q
                        // (CWorkspace: need M*M+2*M, prefer M*M+M+M*NB)
                        // (RWorkspace: 0)
                        c.zgelqf(
                            m,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Copy L to WORK(IU), zeroing out above it
                        c.zlacpy(
                            b'L',
                            m,
                            m,
                            Z::A(0),
                            lda,
                            Z::W(zo(iu)?),
                            ldwrku,
                        )?;
                        c.zlaset(
                            b'U',
                            m - 1,
                            m - 1,
                            CZERO,
                            CZERO,
                            Z::W(zo(iu + ldwrku)?),
                            ldwrku,
                        )?;
                        // Generate Q in A
                        // (CWorkspace: need M*M+2*M, prefer M*M+M+M*NB)
                        // (RWorkspace: 0)
                        c.zunglq(
                            m,
                            n,
                            m,
                            Z::A(0),
                            lda,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        ie = 1;
                        itauq = itau;
                        itaup = itauq + m;
                        iwork = itaup + m;
                        // Bidiagonalize L in WORK(IU), copying result to U
                        // (CWorkspace: need M*M+3*M, prefer M*M+2*M+2*M*NB)
                        // (RWorkspace: need M)
                        c.zgebrd(
                            m,
                            m,
                            Z::W(zo(iu)?),
                            ldwrku,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::W(zo(itauq)?),
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        c.zlacpy(
                            b'L',
                            m,
                            m,
                            Z::W(zo(iu)?),
                            ldwrku,
                            Z::U(0),
                            ldu,
                        )?;
                        // Generate right bidiagonalizing vectors in WORK(IU)
                        // (CWorkspace: need   M*M+3*M-1,
                        // prefer M*M+2*M+(M-1)*NB)
                        // (RWorkspace: 0)
                        c.zungbr(
                            b'P',
                            m,
                            m,
                            m,
                            Z::W(zo(iu)?),
                            ldwrku,
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Generate left bidiagonalizing vectors in U
                        // (CWorkspace: need M*M+3*M, prefer M*M+2*M+M*NB)
                        // (RWorkspace: 0)
                        c.zungbr(
                            b'Q',
                            m,
                            m,
                            m,
                            Z::U(0),
                            ldu,
                            Z::W(zo(itauq)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        irwork = ie + m;
                        // Perform bidiagonal QR iteration, computing left
                        // singular vectors of L in U and computing right
                        // singular vectors of L in WORK(IU)
                        // (CWorkspace: need M*M)
                        // (RWorkspace: need BDSPAC)
                        info = c.zbdsqr(
                            b'U',
                            m,
                            m,
                            m,
                            0,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::W(zo(iu)?),
                            ldwrku,
                            Z::U(0),
                            ldu,
                            Z::Cdum,
                            1,
                            R::Rw(zo(irwork)?),
                        )?;
                        // Multiply right singular vectors of L in WORK(IU) by
                        // Q in A, storing result in VT
                        // (CWorkspace: need M*M)
                        // (RWorkspace: 0)
                        c.zgemm(
                            b'N',
                            b'N',
                            m,
                            n,
                            m,
                            CONE,
                            Z::W(zo(iu)?),
                            ldwrku,
                            Z::A(0),
                            lda,
                            CZERO,
                            Z::Vt(0),
                            ldvt,
                        )?;
                    } else {
                        // Insufficient workspace for a fast algorithm
                        itau = 1;
                        iwork = itau + m;
                        // Compute A=L*Q, copying result to VT
                        // (CWorkspace: need 2*M, prefer M+M*NB)
                        // (RWorkspace: 0)
                        c.zgelqf(
                            m,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        c.zlacpy(b'U', m, n, Z::A(0), lda, Z::Vt(0), ldvt)?;
                        // Generate Q in VT
                        // (CWorkspace: need 2*M, prefer M+M*NB)
                        // (RWorkspace: 0)
                        c.zunglq(
                            m,
                            n,
                            m,
                            Z::Vt(0),
                            ldvt,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Copy L to U, zeroing out above it
                        c.zlacpy(b'L', m, m, Z::A(0), lda, Z::U(0), ldu)?;
                        c.zlaset(
                            b'U',
                            m - 1,
                            m - 1,
                            CZERO,
                            CZERO,
                            Z::U(zi(1, 2, ldu)?),
                            ldu,
                        )?;
                        ie = 1;
                        itauq = itau;
                        itaup = itauq + m;
                        iwork = itaup + m;
                        // Bidiagonalize L in U
                        // (CWorkspace: need 3*M, prefer 2*M+2*M*NB)
                        // (RWorkspace: need M)
                        c.zgebrd(
                            m,
                            m,
                            Z::U(0),
                            ldu,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::W(zo(itauq)?),
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Multiply right bidiagonalizing vectors in U by Q
                        // in VT
                        // (CWorkspace: need 2*M+N, prefer 2*M+N*NB)
                        // (RWorkspace: 0)
                        c.zunmbr(
                            b'P',
                            b'L',
                            b'C',
                            m,
                            n,
                            m,
                            Z::U(0),
                            ldu,
                            Z::W(zo(itaup)?),
                            Z::Vt(0),
                            ldvt,
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Generate left bidiagonalizing vectors in U
                        // (CWorkspace: need 3*M, prefer 2*M+M*NB)
                        // (RWorkspace: 0)
                        c.zungbr(
                            b'Q',
                            m,
                            m,
                            m,
                            Z::U(0),
                            ldu,
                            Z::W(zo(itauq)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        irwork = ie + m;
                        // Perform bidiagonal QR iteration, computing left
                        // singular vectors of A in U and computing right
                        // singular vectors of A in VT
                        // (CWorkspace: 0)
                        // (RWorkspace: need BDSPAC)
                        info = c.zbdsqr(
                            b'U',
                            m,
                            n,
                            m,
                            0,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::Vt(0),
                            ldvt,
                            Z::U(0),
                            ldu,
                            Z::Cdum,
                            1,
                            R::Rw(zo(irwork)?),
                        )?;
                    }
                }
            } else if wntva {
                if wntun {
                    // Path 7t(N much larger than M, JOBU='N', JOBVT='A') (zgesvd.f:3052)
                    // N right singular vectors to be computed in VT and
                    // no left singular vectors to be computed
                    if lwork >= m * m + imax(n + m, 3 * m) {
                        // Sufficient workspace for a fast algorithm
                        ir = 1;
                        if lwork >= wrkbl + lda * m {
                            // WORK(IR) is LDA by M
                            ldwrkr = lda;
                        } else {
                            // WORK(IR) is M by M
                            ldwrkr = m;
                        }
                        itau = ir + ldwrkr * m;
                        iwork = itau + m;
                        // Compute A=L*Q, copying result to VT
                        // (CWorkspace: need M*M+2*M, prefer M*M+M+M*NB)
                        // (RWorkspace: 0)
                        c.zgelqf(
                            m,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        c.zlacpy(b'U', m, n, Z::A(0), lda, Z::Vt(0), ldvt)?;
                        // Copy L to WORK(IR), zeroing out above it
                        c.zlacpy(
                            b'L',
                            m,
                            m,
                            Z::A(0),
                            lda,
                            Z::W(zo(ir)?),
                            ldwrkr,
                        )?;
                        c.zlaset(
                            b'U',
                            m - 1,
                            m - 1,
                            CZERO,
                            CZERO,
                            Z::W(zo(ir + ldwrkr)?),
                            ldwrkr,
                        )?;
                        // Generate Q in VT
                        // (CWorkspace: need M*M+M+N, prefer M*M+M+N*NB)
                        // (RWorkspace: 0)
                        c.zunglq(
                            n,
                            n,
                            m,
                            Z::Vt(0),
                            ldvt,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        ie = 1;
                        itauq = itau;
                        itaup = itauq + m;
                        iwork = itaup + m;
                        // Bidiagonalize L in WORK(IR)
                        // (CWorkspace: need M*M+3*M, prefer M*M+2*M+2*M*NB)
                        // (RWorkspace: need M)
                        c.zgebrd(
                            m,
                            m,
                            Z::W(zo(ir)?),
                            ldwrkr,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::W(zo(itauq)?),
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Generate right bidiagonalizing vectors in WORK(IR)
                        // (CWorkspace: need   M*M+3*M-1,
                        // prefer M*M+2*M+(M-1)*NB)
                        // (RWorkspace: 0)
                        c.zungbr(
                            b'P',
                            m,
                            m,
                            m,
                            Z::W(zo(ir)?),
                            ldwrkr,
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        irwork = ie + m;
                        // Perform bidiagonal QR iteration, computing right
                        // singular vectors of L in WORK(IR)
                        // (CWorkspace: need M*M)
                        // (RWorkspace: need BDSPAC)
                        info = c.zbdsqr(
                            b'U',
                            m,
                            m,
                            0,
                            0,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::W(zo(ir)?),
                            ldwrkr,
                            Z::Cdum,
                            1,
                            Z::Cdum,
                            1,
                            R::Rw(zo(irwork)?),
                        )?;
                        // Multiply right singular vectors of L in WORK(IR) by
                        // Q in VT, storing result in A
                        // (CWorkspace: need M*M)
                        // (RWorkspace: 0)
                        c.zgemm(
                            b'N',
                            b'N',
                            m,
                            n,
                            m,
                            CONE,
                            Z::W(zo(ir)?),
                            ldwrkr,
                            Z::Vt(0),
                            ldvt,
                            CZERO,
                            Z::A(0),
                            lda,
                        )?;
                        // Copy right singular vectors of A from A to VT
                        c.zlacpy(b'F', m, n, Z::A(0), lda, Z::Vt(0), ldvt)?;
                    } else {
                        // Insufficient workspace for a fast algorithm
                        itau = 1;
                        iwork = itau + m;
                        // Compute A=L*Q, copying result to VT
                        // (CWorkspace: need 2*M, prefer M+M*NB)
                        // (RWorkspace: 0)
                        c.zgelqf(
                            m,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        c.zlacpy(b'U', m, n, Z::A(0), lda, Z::Vt(0), ldvt)?;
                        // Generate Q in VT
                        // (CWorkspace: need M+N, prefer M+N*NB)
                        // (RWorkspace: 0)
                        c.zunglq(
                            n,
                            n,
                            m,
                            Z::Vt(0),
                            ldvt,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        ie = 1;
                        itauq = itau;
                        itaup = itauq + m;
                        iwork = itaup + m;
                        // Zero out above L in A
                        c.zlaset(
                            b'U',
                            m - 1,
                            m - 1,
                            CZERO,
                            CZERO,
                            Z::A(zi(1, 2, lda)?),
                            lda,
                        )?;
                        // Bidiagonalize L in A
                        // (CWorkspace: need 3*M, prefer 2*M+2*M*NB)
                        // (RWorkspace: need M)
                        c.zgebrd(
                            m,
                            m,
                            Z::A(0),
                            lda,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::W(zo(itauq)?),
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Multiply right bidiagonalizing vectors in A by Q
                        // in VT
                        // (CWorkspace: need 2*M+N, prefer 2*M+N*NB)
                        // (RWorkspace: 0)
                        c.zunmbr(
                            b'P',
                            b'L',
                            b'C',
                            m,
                            n,
                            m,
                            Z::A(0),
                            lda,
                            Z::W(zo(itaup)?),
                            Z::Vt(0),
                            ldvt,
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        irwork = ie + m;
                        // Perform bidiagonal QR iteration, computing right
                        // singular vectors of A in VT
                        // (CWorkspace: 0)
                        // (RWorkspace: need BDSPAC)
                        info = c.zbdsqr(
                            b'U',
                            m,
                            n,
                            0,
                            0,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::Vt(0),
                            ldvt,
                            Z::Cdum,
                            1,
                            Z::Cdum,
                            1,
                            R::Rw(zo(irwork)?),
                        )?;
                    }
                } else if wntuo {
                    // Path 8t(N much larger than M, JOBU='O', JOBVT='A') (zgesvd.f:3203)
                    // N right singular vectors to be computed in VT and
                    // M left singular vectors to be overwritten on A
                    if lwork >= 2 * m * m + imax(n + m, 3 * m) {
                        // Sufficient workspace for a fast algorithm
                        iu = 1;
                        if lwork >= wrkbl + 2 * lda * m {
                            // WORK(IU) is LDA by M and WORK(IR) is LDA by M
                            ldwrku = lda;
                            ir = iu + ldwrku * m;
                            ldwrkr = lda;
                        } else if lwork >= wrkbl + (lda + m) * m {
                            // WORK(IU) is LDA by M and WORK(IR) is M by M
                            ldwrku = lda;
                            ir = iu + ldwrku * m;
                            ldwrkr = m;
                        } else {
                            // WORK(IU) is M by M and WORK(IR) is M by M
                            ldwrku = m;
                            ir = iu + ldwrku * m;
                            ldwrkr = m;
                        }
                        itau = ir + ldwrkr * m;
                        iwork = itau + m;
                        // Compute A=L*Q, copying result to VT
                        // (CWorkspace: need 2*M*M+2*M, prefer 2*M*M+M+M*NB)
                        // (RWorkspace: 0)
                        c.zgelqf(
                            m,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        c.zlacpy(b'U', m, n, Z::A(0), lda, Z::Vt(0), ldvt)?;
                        // Generate Q in VT
                        // (CWorkspace: need 2*M*M+M+N, prefer 2*M*M+M+N*NB)
                        // (RWorkspace: 0)
                        c.zunglq(
                            n,
                            n,
                            m,
                            Z::Vt(0),
                            ldvt,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Copy L to WORK(IU), zeroing out above it
                        c.zlacpy(
                            b'L',
                            m,
                            m,
                            Z::A(0),
                            lda,
                            Z::W(zo(iu)?),
                            ldwrku,
                        )?;
                        c.zlaset(
                            b'U',
                            m - 1,
                            m - 1,
                            CZERO,
                            CZERO,
                            Z::W(zo(iu + ldwrku)?),
                            ldwrku,
                        )?;
                        ie = 1;
                        itauq = itau;
                        itaup = itauq + m;
                        iwork = itaup + m;
                        // Bidiagonalize L in WORK(IU), copying result to
                        // WORK(IR)
                        // (CWorkspace: need   2*M*M+3*M,
                        // prefer 2*M*M+2*M+2*M*NB)
                        // (RWorkspace: need   M)
                        c.zgebrd(
                            m,
                            m,
                            Z::W(zo(iu)?),
                            ldwrku,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::W(zo(itauq)?),
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        c.zlacpy(
                            b'L',
                            m,
                            m,
                            Z::W(zo(iu)?),
                            ldwrku,
                            Z::W(zo(ir)?),
                            ldwrkr,
                        )?;
                        // Generate right bidiagonalizing vectors in WORK(IU)
                        // (CWorkspace: need   2*M*M+3*M-1,
                        // prefer 2*M*M+2*M+(M-1)*NB)
                        // (RWorkspace: 0)
                        c.zungbr(
                            b'P',
                            m,
                            m,
                            m,
                            Z::W(zo(iu)?),
                            ldwrku,
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Generate left bidiagonalizing vectors in WORK(IR)
                        // (CWorkspace: need 2*M*M+3*M, prefer 2*M*M+2*M+M*NB)
                        // (RWorkspace: 0)
                        c.zungbr(
                            b'Q',
                            m,
                            m,
                            m,
                            Z::W(zo(ir)?),
                            ldwrkr,
                            Z::W(zo(itauq)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        irwork = ie + m;
                        // Perform bidiagonal QR iteration, computing left
                        // singular vectors of L in WORK(IR) and computing
                        // right singular vectors of L in WORK(IU)
                        // (CWorkspace: need 2*M*M)
                        // (RWorkspace: need BDSPAC)
                        info = c.zbdsqr(
                            b'U',
                            m,
                            m,
                            m,
                            0,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::W(zo(iu)?),
                            ldwrku,
                            Z::W(zo(ir)?),
                            ldwrkr,
                            Z::Cdum,
                            1,
                            R::Rw(zo(irwork)?),
                        )?;
                        // Multiply right singular vectors of L in WORK(IU) by
                        // Q in VT, storing result in A
                        // (CWorkspace: need M*M)
                        // (RWorkspace: 0)
                        c.zgemm(
                            b'N',
                            b'N',
                            m,
                            n,
                            m,
                            CONE,
                            Z::W(zo(iu)?),
                            ldwrku,
                            Z::Vt(0),
                            ldvt,
                            CZERO,
                            Z::A(0),
                            lda,
                        )?;
                        // Copy right singular vectors of A from A to VT
                        c.zlacpy(b'F', m, n, Z::A(0), lda, Z::Vt(0), ldvt)?;
                        // Copy left singular vectors of A from WORK(IR) to A
                        c.zlacpy(
                            b'F',
                            m,
                            m,
                            Z::W(zo(ir)?),
                            ldwrkr,
                            Z::A(0),
                            lda,
                        )?;
                    } else {
                        // Insufficient workspace for a fast algorithm
                        itau = 1;
                        iwork = itau + m;
                        // Compute A=L*Q, copying result to VT
                        // (CWorkspace: need 2*M, prefer M+M*NB)
                        // (RWorkspace: 0)
                        c.zgelqf(
                            m,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        c.zlacpy(b'U', m, n, Z::A(0), lda, Z::Vt(0), ldvt)?;
                        // Generate Q in VT
                        // (CWorkspace: need M+N, prefer M+N*NB)
                        // (RWorkspace: 0)
                        c.zunglq(
                            n,
                            n,
                            m,
                            Z::Vt(0),
                            ldvt,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        ie = 1;
                        itauq = itau;
                        itaup = itauq + m;
                        iwork = itaup + m;
                        // Zero out above L in A
                        c.zlaset(
                            b'U',
                            m - 1,
                            m - 1,
                            CZERO,
                            CZERO,
                            Z::A(zi(1, 2, lda)?),
                            lda,
                        )?;
                        // Bidiagonalize L in A
                        // (CWorkspace: need 3*M, prefer 2*M+2*M*NB)
                        // (RWorkspace: need M)
                        c.zgebrd(
                            m,
                            m,
                            Z::A(0),
                            lda,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::W(zo(itauq)?),
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Multiply right bidiagonalizing vectors in A by Q
                        // in VT
                        // (CWorkspace: need 2*M+N, prefer 2*M+N*NB)
                        // (RWorkspace: 0)
                        c.zunmbr(
                            b'P',
                            b'L',
                            b'C',
                            m,
                            n,
                            m,
                            Z::A(0),
                            lda,
                            Z::W(zo(itaup)?),
                            Z::Vt(0),
                            ldvt,
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Generate left bidiagonalizing vectors in A
                        // (CWorkspace: need 3*M, prefer 2*M+M*NB)
                        // (RWorkspace: 0)
                        c.zungbr(
                            b'Q',
                            m,
                            m,
                            m,
                            Z::A(0),
                            lda,
                            Z::W(zo(itauq)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        irwork = ie + m;
                        // Perform bidiagonal QR iteration, computing left
                        // singular vectors of A in A and computing right
                        // singular vectors of A in VT
                        // (CWorkspace: 0)
                        // (RWorkspace: need BDSPAC)
                        info = c.zbdsqr(
                            b'U',
                            m,
                            n,
                            m,
                            0,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::Vt(0),
                            ldvt,
                            Z::A(0),
                            lda,
                            Z::Cdum,
                            1,
                            R::Rw(zo(irwork)?),
                        )?;
                    }
                } else if wntuas {
                    // Path 9t(N much larger than M, JOBU='S' or 'A', (zgesvd.f:3392)
                    // JOBVT='A')
                    // N right singular vectors to be computed in VT and
                    // M left singular vectors to be computed in U
                    if lwork >= m * m + imax(n + m, 3 * m) {
                        // Sufficient workspace for a fast algorithm
                        iu = 1;
                        if lwork >= wrkbl + lda * m {
                            // WORK(IU) is LDA by M
                            ldwrku = lda;
                        } else {
                            // WORK(IU) is M by M
                            ldwrku = m;
                        }
                        itau = iu + ldwrku * m;
                        iwork = itau + m;
                        // Compute A=L*Q, copying result to VT
                        // (CWorkspace: need M*M+2*M, prefer M*M+M+M*NB)
                        // (RWorkspace: 0)
                        c.zgelqf(
                            m,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        c.zlacpy(b'U', m, n, Z::A(0), lda, Z::Vt(0), ldvt)?;
                        // Generate Q in VT
                        // (CWorkspace: need M*M+M+N, prefer M*M+M+N*NB)
                        // (RWorkspace: 0)
                        c.zunglq(
                            n,
                            n,
                            m,
                            Z::Vt(0),
                            ldvt,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Copy L to WORK(IU), zeroing out above it
                        c.zlacpy(
                            b'L',
                            m,
                            m,
                            Z::A(0),
                            lda,
                            Z::W(zo(iu)?),
                            ldwrku,
                        )?;
                        c.zlaset(
                            b'U',
                            m - 1,
                            m - 1,
                            CZERO,
                            CZERO,
                            Z::W(zo(iu + ldwrku)?),
                            ldwrku,
                        )?;
                        ie = 1;
                        itauq = itau;
                        itaup = itauq + m;
                        iwork = itaup + m;
                        // Bidiagonalize L in WORK(IU), copying result to U
                        // (CWorkspace: need M*M+3*M, prefer M*M+2*M+2*M*NB)
                        // (RWorkspace: need M)
                        c.zgebrd(
                            m,
                            m,
                            Z::W(zo(iu)?),
                            ldwrku,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::W(zo(itauq)?),
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        c.zlacpy(
                            b'L',
                            m,
                            m,
                            Z::W(zo(iu)?),
                            ldwrku,
                            Z::U(0),
                            ldu,
                        )?;
                        // Generate right bidiagonalizing vectors in WORK(IU)
                        // (CWorkspace: need M*M+3*M, prefer M*M+2*M+(M-1)*NB)
                        // (RWorkspace: 0)
                        c.zungbr(
                            b'P',
                            m,
                            m,
                            m,
                            Z::W(zo(iu)?),
                            ldwrku,
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Generate left bidiagonalizing vectors in U
                        // (CWorkspace: need M*M+3*M, prefer M*M+2*M+M*NB)
                        // (RWorkspace: 0)
                        c.zungbr(
                            b'Q',
                            m,
                            m,
                            m,
                            Z::U(0),
                            ldu,
                            Z::W(zo(itauq)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        irwork = ie + m;
                        // Perform bidiagonal QR iteration, computing left
                        // singular vectors of L in U and computing right
                        // singular vectors of L in WORK(IU)
                        // (CWorkspace: need M*M)
                        // (RWorkspace: need BDSPAC)
                        info = c.zbdsqr(
                            b'U',
                            m,
                            m,
                            m,
                            0,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::W(zo(iu)?),
                            ldwrku,
                            Z::U(0),
                            ldu,
                            Z::Cdum,
                            1,
                            R::Rw(zo(irwork)?),
                        )?;
                        // Multiply right singular vectors of L in WORK(IU) by
                        // Q in VT, storing result in A
                        // (CWorkspace: need M*M)
                        // (RWorkspace: 0)
                        c.zgemm(
                            b'N',
                            b'N',
                            m,
                            n,
                            m,
                            CONE,
                            Z::W(zo(iu)?),
                            ldwrku,
                            Z::Vt(0),
                            ldvt,
                            CZERO,
                            Z::A(0),
                            lda,
                        )?;
                        // Copy right singular vectors of A from A to VT
                        c.zlacpy(b'F', m, n, Z::A(0), lda, Z::Vt(0), ldvt)?;
                    } else {
                        // Insufficient workspace for a fast algorithm
                        itau = 1;
                        iwork = itau + m;
                        // Compute A=L*Q, copying result to VT
                        // (CWorkspace: need 2*M, prefer M+M*NB)
                        // (RWorkspace: 0)
                        c.zgelqf(
                            m,
                            n,
                            Z::A(0),
                            lda,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        c.zlacpy(b'U', m, n, Z::A(0), lda, Z::Vt(0), ldvt)?;
                        // Generate Q in VT
                        // (CWorkspace: need M+N, prefer M+N*NB)
                        // (RWorkspace: 0)
                        c.zunglq(
                            n,
                            n,
                            m,
                            Z::Vt(0),
                            ldvt,
                            Z::W(zo(itau)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Copy L to U, zeroing out above it
                        c.zlacpy(b'L', m, m, Z::A(0), lda, Z::U(0), ldu)?;
                        c.zlaset(
                            b'U',
                            m - 1,
                            m - 1,
                            CZERO,
                            CZERO,
                            Z::U(zi(1, 2, ldu)?),
                            ldu,
                        )?;
                        ie = 1;
                        itauq = itau;
                        itaup = itauq + m;
                        iwork = itaup + m;
                        // Bidiagonalize L in U
                        // (CWorkspace: need 3*M, prefer 2*M+2*M*NB)
                        // (RWorkspace: need M)
                        c.zgebrd(
                            m,
                            m,
                            Z::U(0),
                            ldu,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::W(zo(itauq)?),
                            Z::W(zo(itaup)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Multiply right bidiagonalizing vectors in U by Q
                        // in VT
                        // (CWorkspace: need 2*M+N, prefer 2*M+N*NB)
                        // (RWorkspace: 0)
                        c.zunmbr(
                            b'P',
                            b'L',
                            b'C',
                            m,
                            n,
                            m,
                            Z::U(0),
                            ldu,
                            Z::W(zo(itaup)?),
                            Z::Vt(0),
                            ldvt,
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        // Generate left bidiagonalizing vectors in U
                        // (CWorkspace: need 3*M, prefer 2*M+M*NB)
                        // (RWorkspace: 0)
                        c.zungbr(
                            b'Q',
                            m,
                            m,
                            m,
                            Z::U(0),
                            ldu,
                            Z::W(zo(itauq)?),
                            Z::W(zo(iwork)?),
                            lwork - iwork + 1,
                        )?;
                        irwork = ie + m;
                        // Perform bidiagonal QR iteration, computing left
                        // singular vectors of A in U and computing right
                        // singular vectors of A in VT
                        // (CWorkspace: 0)
                        // (RWorkspace: need BDSPAC)
                        info = c.zbdsqr(
                            b'U',
                            m,
                            n,
                            m,
                            0,
                            R::S(0),
                            R::Rw(zo(ie)?),
                            Z::Vt(0),
                            ldvt,
                            Z::U(0),
                            ldu,
                            Z::Cdum,
                            1,
                            R::Rw(zo(irwork)?),
                        )?;
                    }
                }
            }
        } else {
            // N .LT. MNTHR
            // Path 10t(N greater than M, but not much larger) (zgesvd.f:3568)
            // Reduce to bidiagonal form without LQ decomposition
            ie = 1;
            itauq = 1;
            itaup = itauq + m;
            iwork = itaup + m;
            // Bidiagonalize A
            // (CWorkspace: need 2*M+N, prefer 2*M+(M+N)*NB)
            // (RWorkspace: M)
            c.zgebrd(
                m,
                n,
                Z::A(0),
                lda,
                R::S(0),
                R::Rw(zo(ie)?),
                Z::W(zo(itauq)?),
                Z::W(zo(itaup)?),
                Z::W(zo(iwork)?),
                lwork - iwork + 1,
            )?;
            if wntuas {
                // If left singular vectors desired in U, copy result to U
                // and generate left bidiagonalizing vectors in U
                // (CWorkspace: need 3*M-1, prefer 2*M+(M-1)*NB)
                // (RWorkspace: 0)
                c.zlacpy(b'L', m, m, Z::A(0), lda, Z::U(0), ldu)?;
                c.zungbr(
                    b'Q',
                    m,
                    m,
                    n,
                    Z::U(0),
                    ldu,
                    Z::W(zo(itauq)?),
                    Z::W(zo(iwork)?),
                    lwork - iwork + 1,
                )?;
            }
            if wntvas {
                // If right singular vectors desired in VT, copy result to
                // VT and generate right bidiagonalizing vectors in VT
                // (CWorkspace: need 2*M+NRVT, prefer 2*M+NRVT*NB)
                // (RWorkspace: 0)
                c.zlacpy(b'U', m, n, Z::A(0), lda, Z::Vt(0), ldvt)?;
                if wntva {
                    nrvt = n;
                }
                if wntvs {
                    nrvt = m;
                }
                c.zungbr(
                    b'P',
                    nrvt,
                    n,
                    m,
                    Z::Vt(0),
                    ldvt,
                    Z::W(zo(itaup)?),
                    Z::W(zo(iwork)?),
                    lwork - iwork + 1,
                )?;
            }
            if wntuo {
                // If left singular vectors desired in A, generate left
                // bidiagonalizing vectors in A
                // (CWorkspace: need 3*M-1, prefer 2*M+(M-1)*NB)
                // (RWorkspace: 0)
                c.zungbr(
                    b'Q',
                    m,
                    m,
                    n,
                    Z::A(0),
                    lda,
                    Z::W(zo(itauq)?),
                    Z::W(zo(iwork)?),
                    lwork - iwork + 1,
                )?;
            }
            if wntvo {
                // If right singular vectors desired in A, generate right
                // bidiagonalizing vectors in A
                // (CWorkspace: need 3*M, prefer 2*M+M*NB)
                // (RWorkspace: 0)
                c.zungbr(
                    b'P',
                    m,
                    n,
                    m,
                    Z::A(0),
                    lda,
                    Z::W(zo(itaup)?),
                    Z::W(zo(iwork)?),
                    lwork - iwork + 1,
                )?;
            }
            irwork = ie + m;
            if wntuas || wntuo {
                nru = m;
            }
            if wntun {
                nru = 0;
            }
            if wntvas || wntvo {
                ncvt = n;
            }
            if wntvn {
                ncvt = 0;
            }
            if (!wntuo) && (!wntvo) {
                // Perform bidiagonal QR iteration, if desired, computing
                // left singular vectors in U and computing right singular
                // vectors in VT
                // (CWorkspace: 0)
                // (RWorkspace: need BDSPAC)
                info = c.zbdsqr(
                    b'L',
                    m,
                    ncvt,
                    nru,
                    0,
                    R::S(0),
                    R::Rw(zo(ie)?),
                    Z::Vt(0),
                    ldvt,
                    Z::U(0),
                    ldu,
                    Z::Cdum,
                    1,
                    R::Rw(zo(irwork)?),
                )?;
            } else if (!wntuo) && wntvo {
                // Perform bidiagonal QR iteration, if desired, computing
                // left singular vectors in U and computing right singular
                // vectors in A
                // (CWorkspace: 0)
                // (RWorkspace: need BDSPAC)
                info = c.zbdsqr(
                    b'L',
                    m,
                    ncvt,
                    nru,
                    0,
                    R::S(0),
                    R::Rw(zo(ie)?),
                    Z::A(0),
                    lda,
                    Z::U(0),
                    ldu,
                    Z::Cdum,
                    1,
                    R::Rw(zo(irwork)?),
                )?;
            } else {
                // Perform bidiagonal QR iteration, if desired, computing
                // left singular vectors in A and computing right singular
                // vectors in VT
                // (CWorkspace: 0)
                // (RWorkspace: need BDSPAC)
                info = c.zbdsqr(
                    b'L',
                    m,
                    ncvt,
                    nru,
                    0,
                    R::S(0),
                    R::Rw(zo(ie)?),
                    Z::Vt(0),
                    ldvt,
                    Z::A(0),
                    lda,
                    Z::Cdum,
                    1,
                    R::Rw(zo(irwork)?),
                )?;
            }
        }
    }
    // Undo scaling if necessary
    Ok((info, ie))
}
