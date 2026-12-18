// SPDX-License-Identifier: GPL-3.0-only
//! Reference LAPACK 3.12.0 complex nonsymmetric eigensolver (`SRC/zgeev.f`
//! and callees: `zgebal.f`, `zgebak.f`, `zgehrd.f` with `zlahr2.f`,
//! `zlarfb.f`, `zlarft.f`, `zgehd2.f`, `zunghr.f`, `zhseqr.f`, `zlahqr.f`,
//! the multishift `zlaqr0.f`-`zlaqr5.f` with `ztrexc.f`, `zlartg.f90`,
//! `zrot.f`, `zunmhr.f`, `zunmqr.f`, `zunm2r.f` and `iparmq.f`, `zlaset.f`,
//! `zlatrs.f`, `ztrevc3.f`, `zlascl.f` `'G'`), double precision, as the MESA
//! SDK `26.6.1` builds them (`gfortran -O2 -fPIC`, with CRMATH `abs_c_dp`,
//! `sqrt_c_dp`, `log_r_sp` and `dcmplx`).

use super::aux::{fmax, fmin};
use super::blas::{dscal, idamax};
use super::zaux::{zlacgv, zlacpy, zladiv, zlange, zlarf, zlarfg};
use super::zblas::{
    dcabs1, dzasum, dznrm2, izamax, zaxpy, zcopy, zdotc, zdotu, zdscal, zgemm,
    zgemv, zscal, zswap_in, ztrmm_right, ztrmv, ztrsv,
};
use super::zqr::{zlarfb, zunmqr};
use super::zsvd::zungqr;
use super::{dlamch, ix, lsame, LapackError};
use crate::crmath;
use crate::fcomplex::Cplx;
use spyres_math::{
    f_add_mesa, f_div_mesa, f_mul_mesa, f_sqrt_mesa, f_sub_mesa,
};

const ZERO: Cplx = Cplx::new(0.0, 0.0);
const ONE: Cplx = Cplx::new(1.0, 0.0);
const NB32: usize = 32;
const NX128: usize = 128;
const NB64: usize = 64;
const NMIN75: usize = 75;

fn bad(routine: &'static str, info: i32) -> LapackError {
    LapackError::IllegalArgument { routine, info }
}

/// `CABS2` of `ZLATRS`: the real-part term is the `addsd` destination
/// (`zlatrs.o:0x2ae`, `:0x7ed`, SDK `liblapack.a`, #1606).
#[inline]
fn cabs2(z: Cplx) -> f64 {
    f_add_mesa((z.re / 2.0).abs(), (z.im / 2.0).abs())
}

/// Output of [`zgeev`].
#[derive(Debug, Clone, PartialEq)]
pub struct Zgeev {
    /// Complex eigenvalues of length `n`.
    pub w: Vec<Cplx>,
    /// `WORK(1)` on exit (`MAXWRK`).
    pub work1: Cplx,
    /// `INFO` from `ZHSEQR` (`0` on convergence).
    pub info: usize,
}

/// `ZLASET` (`SRC/zlaset.f`): initialize an `m x n` complex matrix with
/// `alpha` off-diagonal and `beta` on the diagonal.
pub fn zlaset(
    uplo: u8,
    m: usize,
    n: usize,
    alpha: Cplx,
    beta: Cplx,
    a: &mut [Cplx],
    lda: usize,
) {
    if lsame(uplo, b'U') {
        for j in 2..=n {
            for i in 1..=m.min(j - 1) {
                a[ix(i, j, lda)] = alpha;
            }
        }
    } else if lsame(uplo, b'L') {
        for j in 1..=m.min(n) {
            for i in j + 1..=m {
                a[ix(i, j, lda)] = alpha;
            }
        }
    } else {
        for j in 1..=n {
            for i in 1..=m {
                a[ix(i, j, lda)] = alpha;
            }
        }
    }
    for i in 1..=m.min(n) {
        a[ix(i, i, lda)] = beta;
    }
}

/// `ZLASCL` (`SRC/zlascl.f`), `TYPE = 'G'`: multiply `m x n` `A` by
/// real ratio `cto/cfrom`.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] on invalid dimensions or `NaN`/`0`.
#[allow(clippy::float_cmp)]
pub fn zlascl_g(
    cfrom: f64,
    cto: f64,
    m: usize,
    n: usize,
    a: &mut [Cplx],
    lda: usize,
) -> Result<(), LapackError> {
    if cfrom == 0.0 || cfrom.is_nan() {
        return Err(bad("ZLASCL", -4));
    }
    if cto.is_nan() {
        return Err(bad("ZLASCL", -5));
    }
    if lda < m.max(1) {
        return Err(bad("ZLASCL", -9));
    }
    if n == 0 || m == 0 {
        return Ok(());
    }
    let smlnum = dlamch::SFMIN;
    let bignum = 1.0 / smlnum;
    let mut cfromc = cfrom;
    let mut ctoc = cto;
    loop {
        let cfrom1 = cfromc * smlnum;
        let (mul, done);
        if cfrom1 == cfromc {
            mul = ctoc / cfromc;
            done = true;
        } else {
            let cto1 = ctoc / bignum;
            if cto1 == ctoc {
                mul = ctoc;
                done = true;
                cfromc = 1.0;
            } else if cfrom1.abs() > ctoc.abs() && ctoc != 0.0 {
                mul = smlnum;
                done = false;
                cfromc = cfrom1;
            } else if cto1.abs() > cfromc.abs() {
                mul = bignum;
                done = false;
                ctoc = cto1;
            } else {
                mul = ctoc / cfromc;
                done = true;
                if mul == 1.0 {
                    return Ok(());
                }
            }
        }
        for j in 1..=n {
            for i in 1..=m {
                a[ix(i, j, lda)] = Cplx::real_mul(mul, a[ix(i, j, lda)]);
            }
        }
        if done {
            break;
        }
    }
    Ok(())
}

/// `ZGEBAL` (`SRC/zgebal.f`, SDK CRMATH build using `abs_c_dp`): balance
/// complex `n x n` matrix `A`. Returns `(ilo, ihi)`.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] on invalid `job`/`lda` or `NaN`.
#[allow(clippy::cast_precision_loss, clippy::float_cmp)]
pub fn zgebal(
    job: u8,
    n: usize,
    a: &mut [Cplx],
    lda: usize,
    scale: &mut [f64],
) -> Result<(usize, usize), LapackError> {
    const SCLFAC: f64 = 2.0;
    const FACTOR: f64 = 0.95;

    let want_n = lsame(job, b'N');
    let want_p = lsame(job, b'P');
    let want_s = lsame(job, b'S');
    let want_b = lsame(job, b'B');
    if !want_n && !want_p && !want_s && !want_b {
        return Err(bad("ZGEBAL", -1));
    }
    if lda < n.max(1) {
        return Err(bad("ZGEBAL", -4));
    }
    if n == 0 {
        return Ok((1, 0));
    }
    if want_n {
        for s in &mut scale[..n] {
            *s = 1.0;
        }
        return Ok((1, n));
    }

    let mut k = 1_usize;
    let mut l = n;

    if !want_s {
        let mut noconv = true;
        while noconv {
            noconv = false;
            for i in (1..=l).rev() {
                let mut canswap = true;
                for j in 1..=l {
                    let e = a[ix(i, j, lda)];
                    if i != j && (e.re != 0.0 || e.im != 0.0) {
                        canswap = false;
                        break;
                    }
                }
                if canswap {
                    scale[l - 1] = i as f64;
                    if i != l {
                        zswap_in(l, a, ix(1, i, lda), 1, ix(1, l, lda), 1);
                        zswap_in(
                            n - k + 1,
                            a,
                            ix(i, k, lda),
                            lda,
                            ix(l, k, lda),
                            lda,
                        );
                    }
                    noconv = true;
                    if l == 1 {
                        return Ok((1, 1));
                    }
                    l -= 1;
                }
            }
        }

        noconv = true;
        while noconv {
            noconv = false;
            let k_start = k;
            for j in k_start..=l {
                let mut canswap = true;
                for i in k..=l {
                    let e = a[ix(i, j, lda)];
                    if i != j && (e.re != 0.0 || e.im != 0.0) {
                        canswap = false;
                        break;
                    }
                }
                if canswap {
                    scale[k - 1] = j as f64;
                    if j != k {
                        zswap_in(l, a, ix(1, j, lda), 1, ix(1, k, lda), 1);
                        zswap_in(
                            n - k + 1,
                            a,
                            ix(j, k, lda),
                            lda,
                            ix(k, k, lda),
                            lda,
                        );
                    }
                    noconv = true;
                    k += 1;
                }
            }
        }
    }

    for s in &mut scale[k - 1..l] {
        *s = 1.0;
    }

    if want_p {
        return Ok((k, l));
    }

    let sfmin1 = dlamch::SFMIN / dlamch::PREC;
    let sfmax1 = 1.0 / sfmin1;
    let sfmin2 = sfmin1 * SCLFAC;
    let sfmax2 = 1.0 / sfmin2;

    let mut noconv = true;
    while noconv {
        noconv = false;
        for i in k..=l {
            let mut c = dznrm2(l - k + 1, &a[ix(k, i, lda)..], 1);
            let mut r = dznrm2(l - k + 1, &a[ix(i, k, lda)..], lda);
            let ica = izamax(l, &a[ix(1, i, lda)..], 1);
            let mut ca = crmath::abs_c(a[ix(ica, i, lda)]);
            let ira = izamax(n - k + 1, &a[ix(i, k, lda)..], lda);
            let mut ra = crmath::abs_c(a[ix(i, ira + k - 1, lda)]);
            if c == 0.0 || r == 0.0 {
                continue;
            }
            if (c + ca + r + ra).is_nan() {
                return Err(bad("ZGEBAL", -3));
            }
            let mut g = r / SCLFAC;
            let mut f = 1.0_f64;
            let s = c + r;
            while c < g
                && fmax(fmax(f, c), ca) < sfmax2
                && fmin(fmin(r, g), ra) > sfmin2
            {
                f *= SCLFAC;
                c *= SCLFAC;
                ca *= SCLFAC;
                r /= SCLFAC;
                g /= SCLFAC;
                ra /= SCLFAC;
            }
            g = c / SCLFAC;
            while g >= r
                && fmax(r, ra) < sfmax2
                && fmin(fmin(fmin(f, c), g), ca) > sfmin2
            {
                f /= SCLFAC;
                c /= SCLFAC;
                g /= SCLFAC;
                ca /= SCLFAC;
                r *= SCLFAC;
                ra *= SCLFAC;
            }
            if (c + r) >= FACTOR * s {
                continue;
            }
            if f < 1.0 && scale[i - 1] < 1.0 && f * scale[i - 1] <= sfmin1 {
                continue;
            }
            if f > 1.0 && scale[i - 1] > 1.0 && scale[i - 1] >= sfmax1 / f {
                continue;
            }
            g = 1.0 / f;
            scale[i - 1] *= f;
            noconv = true;
            zdscal(n - k + 1, g, &mut a[ix(i, k, lda)..], lda);
            zdscal(l, f, &mut a[ix(1, i, lda)..], 1);
        }
    }
    Ok((k, l))
}

/// `ZGEBAK` (`SRC/zgebak.f`): back-transform eigenvectors from `ZGEBAL`.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] on invalid arguments.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn zgebak(
    job: u8,
    side: u8,
    n: usize,
    ilo: usize,
    ihi: usize,
    scale: &[f64],
    m: usize,
    v: &mut [Cplx],
    ldv: usize,
) -> Result<(), LapackError> {
    let rightv = lsame(side, b'R');
    let leftv = lsame(side, b'L');
    if !lsame(job, b'N')
        && !lsame(job, b'P')
        && !lsame(job, b'S')
        && !lsame(job, b'B')
    {
        return Err(bad("ZGEBAK", -1));
    }
    if !rightv && !leftv {
        return Err(bad("ZGEBAK", -2));
    }
    if ilo < 1 || ilo > n.max(1) {
        return Err(bad("ZGEBAK", -4));
    }
    if ihi < ilo.min(n) || ihi > n {
        return Err(bad("ZGEBAK", -5));
    }
    if ldv < n.max(1) {
        return Err(bad("ZGEBAK", -9));
    }
    if n == 0 || m == 0 || lsame(job, b'N') {
        return Ok(());
    }
    if ilo != ihi && (lsame(job, b'S') || lsame(job, b'B')) {
        if rightv {
            for i in ilo..=ihi {
                let s = scale[i - 1];
                zdscal(m, s, &mut v[ix(i, 1, ldv)..], ldv);
            }
        }
        if leftv {
            for i in ilo..=ihi {
                let s = 1.0 / scale[i - 1];
                zdscal(m, s, &mut v[ix(i, 1, ldv)..], ldv);
            }
        }
    }
    if lsame(job, b'P') || lsame(job, b'B') {
        for ii in 1..=n {
            let mut i = ii;
            if i >= ilo && i <= ihi {
                continue;
            }
            if i < ilo {
                i = ilo - ii;
            }
            let k = scale[i - 1] as usize;
            if k == i {
                continue;
            }
            zswap_in(m, v, ix(i, 1, ldv), ldv, ix(k, 1, ldv), ldv);
        }
    }
    Ok(())
}

/// `ZGEHD2` (`SRC/zgehd2.f`): unblocked reduction to upper Hessenberg form.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] or [`zlarf`] errors.
pub fn zgehd2(
    n: usize,
    ilo: usize,
    ihi: usize,
    a: &mut [Cplx],
    lda: usize,
    tau: &mut [Cplx],
    work: &mut [Cplx],
) -> Result<(), LapackError> {
    if ilo < 1 || ilo > n.max(1) {
        return Err(bad("ZGEHD2", -2));
    }
    if ihi < ilo.min(n) || ihi > n {
        return Err(bad("ZGEHD2", -3));
    }
    if lda < n.max(1) {
        return Err(bad("ZGEHD2", -5));
    }
    if ihi <= ilo {
        return Ok(());
    }
    for i in ilo..ihi {
        let mut alpha = a[ix(i + 1, i, lda)];
        let xs = ix((i + 2).min(n), i, lda);
        let mut v = a[xs..].to_vec();
        tau[i - 1] = zlarfg(ihi - i, &mut alpha, &mut v, 1);
        a[xs..].copy_from_slice(&v);
        a[ix(i + 1, i, lda)] = ONE;

        let hv = a[ix(i + 1, i, lda)..ix(ihi, i, lda) + 1].to_vec();
        zlarf(
            b'R',
            ihi,
            ihi - i,
            &hv,
            1,
            tau[i - 1],
            &mut a[ix(1, i + 1, lda)..],
            lda,
            work,
        )?;
        zlarf(
            b'L',
            ihi - i,
            n - i,
            &hv,
            1,
            tau[i - 1].conj(),
            &mut a[ix(i + 1, i + 1, lda)..],
            lda,
            work,
        )?;
        a[ix(i + 1, i, lda)] = alpha;
    }
    Ok(())
}

/// `ZGEHRD` (`SRC/zgehrd.f`): reduction to upper Hessenberg form, blocked
/// (`ZLAHR2`, `ZGEMM`, `ZTRMM`, `ZLARFB`) when `nh` exceeds the crossover
/// `NX = 128` and the workspace allows `NB >= 2`, then `ZGEHD2` for the
/// rest. `lwork` selects the block size exactly as upstream does
/// (`zgehrd.f:259-286`); the workspace itself is allocated here. Returns
/// `WORK(1)` (`LWKOPT`, or `1` for `nh <= 1`).
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream's argument checks.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]
pub fn zgehrd(
    n: usize,
    ilo: usize,
    ihi: usize,
    a: &mut [Cplx],
    lda: usize,
    tau: &mut [Cplx],
    lwork: isize,
) -> Result<Cplx, LapackError> {
    // zgehrd.f:210-222
    let lquery = lwork == -1;
    if ilo < 1 || ilo > n.max(1) {
        return Err(bad("ZGEHRD", -2));
    }
    if ihi < ilo.min(n) || ihi > n {
        return Err(bad("ZGEHRD", -3));
    }
    if lda < n.max(1) {
        return Err(bad("ZGEHRD", -5));
    }
    if !lquery && lwork < (n.max(1) as isize) {
        return Err(bad("ZGEHRD", -8));
    }
    // NB = MIN(NBMAX, ILAENV(1, 'ZGEHRD')) = MIN(64, 32) (zgehrd.f:228-230)
    let lwkopt = Cplx::from_real((n * NB64.min(NB32) + TSIZE) as f64);
    if lquery {
        return Ok(lwkopt);
    }
    // zgehrd.f:242-247
    for i in 1..ilo {
        tau[i - 1] = ZERO;
    }
    for i in ihi.max(1)..n {
        tau[i - 1] = ZERO;
    }
    // zgehrd.f:251-255
    let nh = (ihi + 1 - ilo) as isize;
    if nh <= 1 {
        return Ok(ONE);
    }
    // Block size, crossover and minimum block size (zgehrd.f:259-286):
    // ILAENV(1/2/3, 'ZGEHRD') = 32 / 2 / 128.
    let ni = n as isize;
    let mut nb = NB64.min(NB32) as isize;
    let mut nbmin: isize = 2;
    let mut nx: isize = 0;
    if nb > 1 && nb < nh {
        nx = nb.max(NX128 as isize);
        if nx < nh && lwork < ni * nb + TSIZE as isize {
            nbmin = 2;
            if lwork >= ni * nbmin + TSIZE as isize {
                nb = (lwork - TSIZE as isize) / ni;
            } else {
                nb = 1;
            }
        }
    }
    let ldwork = n;
    let mut i = ilo;
    if !(nb < nbmin || nb >= nh) {
        // Blocked reduction (zgehrd.f:299-341). WORK holds Y (LDWORK x NB)
        // and, at IWT = 1 + N*NB, T (LDT x NB); ZLARFB reuses the Y area.
        let nb = nb as usize;
        let mut y = vec![ZERO; ldwork * nb];
        let mut t = vec![ZERO; LDT65 * nb];
        let mut wk = vec![ZERO; ldwork * nb];
        while (i as isize) <= ihi as isize - 1 - nx {
            let ib = nb.min(ihi - i);
            // zgehrd.f:307-308
            zlahr2(
                ihi,
                i,
                ib,
                &mut a[ix(1, i, lda)..],
                lda,
                &mut tau[i - 1..],
                &mut t,
                LDT65,
                &mut y,
                ldwork,
            )?;
            // A := A - Y*V**H on the right (zgehrd.f:314-320)
            let ei = a[ix(i + ib, i + ib - 1, lda)];
            a[ix(i + ib, i + ib - 1, lda)] = ONE;
            let bm = ihi - i - ib + 1;
            let vb = get_blk(a, lda, i + ib, i, bm, ib);
            zgemm(
                b'N',
                b'C',
                ihi,
                bm,
                ib,
                -ONE,
                &y,
                ldwork,
                &vb,
                bm.max(1),
                ONE,
                &mut a[ix(1, i + ib, lda)..],
                lda,
            )?;
            a[ix(i + ib, i + ib - 1, lda)] = ei;
            // zgehrd.f:325-331
            ztrmm_right(
                b'L',
                b'C',
                b'U',
                i,
                ib - 1,
                ONE,
                &a[ix(i + 1, i, lda)..],
                lda,
                &mut y,
                ldwork,
            )?;
            for j in 0..ib - 1 {
                zaxpy(
                    i,
                    -ONE,
                    &y[ldwork * j..],
                    1,
                    &mut a[ix(1, i + j + 1, lda)..],
                    1,
                );
            }
            // A := (I - V*T*V**H)**H * A from the left (zgehrd.f:336-340)
            let vm = ihi - i;
            let vb = get_blk(a, lda, i + 1, i, vm, ib);
            zlarfb(
                b'L',
                b'C',
                b'F',
                b'C',
                vm,
                n - i - ib + 1,
                ib,
                &vb,
                vm.max(1),
                &t,
                LDT65,
                &mut a[ix(i + 1, i + ib, lda)..],
                lda,
                &mut wk,
                ldwork,
            )?;
            i += nb;
        }
    }
    // zgehrd.f:346-347
    let mut work = vec![ZERO; n.max(1)];
    zgehd2(n, i, ihi, a, lda, tau, &mut work)?;
    Ok(lwkopt)
}

/// `ZUNGHR` (`SRC/zunghr.f`): generate unitary `Q` from `ZGEHRD`.
/// Returns `WORK(1)` (`LWKOPT`).
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] or [`zungqr`] errors.
#[allow(clippy::cast_precision_loss)]
pub fn zunghr(
    n: usize,
    ilo: usize,
    ihi: usize,
    a: &mut [Cplx],
    lda: usize,
    tau: &[Cplx],
    lwork: isize,
) -> Result<Cplx, LapackError> {
    let lquery = lwork == -1;
    if ilo < 1 || ilo > n.max(1) {
        return Err(bad("ZUNGHR", -2));
    }
    if ihi < ilo.min(n) || ihi > n {
        return Err(bad("ZUNGHR", -3));
    }
    let nh = ihi - ilo;
    if lda < n.max(1) {
        return Err(bad("ZUNGHR", -5));
    }
    if !lquery && lwork < (nh.max(1) as isize) {
        return Err(bad("ZUNGHR", -8));
    }
    let lwkopt = Cplx::from_real((nh.max(1) * NB32) as f64);
    if lquery {
        return Ok(lwkopt);
    }
    if n == 0 {
        return Ok(ONE);
    }
    for j in (ilo + 1..=ihi).rev() {
        for i in 1..j {
            a[ix(i, j, lda)] = ZERO;
        }
        for i in j + 1..=ihi {
            a[ix(i, j, lda)] = a[ix(i, j - 1, lda)];
        }
        for i in ihi + 1..=n {
            a[ix(i, j, lda)] = ZERO;
        }
    }
    for j in 1..=ilo {
        for i in 1..=n {
            a[ix(i, j, lda)] = ZERO;
        }
        a[ix(j, j, lda)] = ONE;
    }
    for j in ihi + 1..=n {
        for i in 1..=n {
            a[ix(i, j, lda)] = ZERO;
        }
        a[ix(j, j, lda)] = ONE;
    }
    if nh > 0 {
        #[allow(clippy::cast_sign_loss)]
        zungqr(
            nh,
            nh,
            nh,
            &mut a[ix(ilo + 1, ilo + 1, lda)..],
            lda,
            &tau[ilo - 1..],
            lwork as usize,
        )?;
    }
    Ok(lwkopt)
}

/// `ZLAHQR` (`SRC/zlahqr.f`, SDK CRMATH build with `abs_c_dp` and
/// `sqrt_c_dp`): complex single-shift QR algorithm on upper Hessenberg `H`.
/// Returns `INFO`.
#[allow(clippy::cast_precision_loss, clippy::float_cmp, clippy::too_many_lines)]
pub fn zlahqr(
    wantt: bool,
    wantz: bool,
    n: usize,
    ilo: usize,
    ihi: usize,
    h: &mut [Cplx],
    ldh: usize,
    w: &mut [Cplx],
    iloz: usize,
    ihiz: usize,
    z: &mut [Cplx],
    ldz: usize,
) -> usize {
    const DAT1: f64 = 3.0 / 4.0;
    const KEXSH: usize = 10;

    if n == 0 {
        return 0;
    }
    if ilo == ihi {
        w[ilo - 1] = h[ix(ilo, ilo, ldh)];
        return 0;
    }
    for j in ilo..=ihi.saturating_sub(3) {
        h[ix(j + 2, j, ldh)] = ZERO;
        h[ix(j + 3, j, ldh)] = ZERO;
    }
    if ilo + 2 <= ihi {
        h[ix(ihi, ihi - 2, ldh)] = ZERO;
    }
    let (jlo, jhi) = if wantt { (1, n) } else { (ilo, ihi) };
    for i in ilo + 1..=ihi {
        if h[ix(i, i - 1, ldh)].im != 0.0 {
            let mut sc =
                h[ix(i, i - 1, ldh)].div_real(dcabs1(h[ix(i, i - 1, ldh)]));
            sc = sc.conj().div_real(crmath::abs_c(sc));
            h[ix(i, i - 1, ldh)] =
                Cplx::from_real(crmath::abs_c(h[ix(i, i - 1, ldh)]));
            zscal(jhi - i + 1, sc, &mut h[ix(i, i, ldh)..], ldh);
            zscal(
                jhi.min(i + 1) - jlo + 1,
                sc.conj(),
                &mut h[ix(jlo, i, ldh)..],
                1,
            );
            if wantz {
                zscal(
                    ihiz - iloz + 1,
                    sc.conj(),
                    &mut z[ix(iloz, i, ldz)..],
                    1,
                );
            }
        }
    }

    let nh = ihi - ilo + 1;
    let nz = ihiz - iloz + 1;
    let safmin = dlamch::SFMIN;
    let ulp = dlamch::PREC;
    let smlnum = safmin * ((nh as f64) / ulp);

    let mut i1 = 1_usize;
    let mut i2 = n;
    let itmax = 30 * 10.max(nh);
    let mut kdefl = 0_usize;
    let mut v = [ZERO; 2];
    let mut i = ihi;

    while i >= ilo {
        let mut l = ilo;
        let mut split = false;
        for _its in 0..=itmax {
            let mut k = i;
            while k > l {
                if dcabs1(h[ix(k, k - 1, ldh)]) <= smlnum {
                    break;
                }
                let mut tst =
                    dcabs1(h[ix(k - 1, k - 1, ldh)]) + dcabs1(h[ix(k, k, ldh)]);
                if tst == 0.0 {
                    if k >= ilo + 2 {
                        tst += h[ix(k - 1, k - 2, ldh)].re.abs();
                    }
                    if k < ihi {
                        tst += h[ix(k + 1, k, ldh)].re.abs();
                    }
                }
                if h[ix(k, k - 1, ldh)].re.abs() <= ulp * tst {
                    let ab = fmax(
                        dcabs1(h[ix(k, k - 1, ldh)]),
                        dcabs1(h[ix(k - 1, k, ldh)]),
                    );
                    let ba = fmin(
                        dcabs1(h[ix(k, k - 1, ldh)]),
                        dcabs1(h[ix(k - 1, k, ldh)]),
                    );
                    let aa = fmax(
                        dcabs1(h[ix(k, k, ldh)]),
                        dcabs1(h[ix(k - 1, k - 1, ldh)] - h[ix(k, k, ldh)]),
                    );
                    let bb = fmin(
                        dcabs1(h[ix(k, k, ldh)]),
                        dcabs1(h[ix(k - 1, k - 1, ldh)] - h[ix(k, k, ldh)]),
                    );
                    let s = aa + ab;
                    if ba * (ab / s) <= fmax(smlnum, ulp * (bb * (aa / s))) {
                        break;
                    }
                }
                k -= 1;
            }
            l = k;
            if l > ilo {
                h[ix(l, l - 1, ldh)] = ZERO;
            }
            if l >= i {
                split = true;
                break;
            }
            kdefl += 1;
            if !wantt {
                i1 = l;
                i2 = i;
            }
            let mut t;
            if kdefl.is_multiple_of(2 * KEXSH) {
                let s = DAT1 * h[ix(i, i - 1, ldh)].re.abs();
                t = Cplx::from_real(s) + h[ix(i, i, ldh)];
            } else if kdefl.is_multiple_of(KEXSH) {
                let s = DAT1 * h[ix(l + 1, l, ldh)].re.abs();
                t = Cplx::from_real(s) + h[ix(l, l, ldh)];
            } else {
                t = h[ix(i, i, ldh)];
                let u = crmath::sqrt_c(h[ix(i - 1, i, ldh)])
                    * crmath::sqrt_c(h[ix(i, i - 1, ldh)]);
                let mut s = dcabs1(u);
                if s != 0.0 {
                    let x = Cplx::real_mul(0.5, h[ix(i - 1, i - 1, ldh)] - t);
                    let sx = dcabs1(x);
                    s = fmax(s, sx);
                    let xs = x.div_real(s);
                    let us = u.div_real(s);
                    let mut y =
                        Cplx::real_mul(s, crmath::sqrt_c(xs * xs + us * us));
                    if sx > 0.0 {
                        let xsx = x.div_real(sx);
                        if xsx.re * y.re + xsx.im * y.im < 0.0 {
                            y = -y;
                        }
                    }
                    t = t - u * zladiv(u, x + y);
                }
            }

            let mut m = i - 1;
            let mut m_hit = false;
            while m > l {
                let h11 = h[ix(m, m, ldh)];
                let h22 = h[ix(m + 1, m + 1, ldh)];
                let h11s = h11 - t;
                let h21 = h[ix(m + 1, m, ldh)].re;
                let s = dcabs1(h11s) + h21.abs();
                let h11s = h11s.div_real(s);
                let h21 = h21 / s;
                v[0] = h11s;
                v[1] = Cplx::from_real(h21);
                let h10 = h[ix(m, m - 1, ldh)].re;
                if h10.abs() * h21.abs()
                    <= ulp * (dcabs1(h11s) * (dcabs1(h11) + dcabs1(h22)))
                {
                    m_hit = true;
                    break;
                }
                m -= 1;
            }
            if !m_hit {
                let h11 = h[ix(l, l, ldh)];
                let h11s = h11 - t;
                let h21 = h[ix(l + 1, l, ldh)].re;
                let s = dcabs1(h11s) + h21.abs();
                v[0] = h11s.div_real(s);
                v[1] = Cplx::from_real(h21 / s);
                m = l;
            }

            for k in m..i {
                if k > m {
                    zcopy(2, &h[ix(k, k - 1, ldh)..], 1, &mut v, 1);
                }
                let (mut v0, mut v1) = (v[0], [v[1]]);
                let t1 = zlarfg(2, &mut v0, &mut v1, 1);
                v = [v0, v1[0]];
                if k > m {
                    h[ix(k, k - 1, ldh)] = v[0];
                    h[ix(k + 1, k - 1, ldh)] = ZERO;
                }
                let v2 = v[1];
                let t2 = (t1 * v2).re;
                for j in k..=i2 {
                    let sum = t1.conj() * h[ix(k, j, ldh)]
                        + Cplx::real_mul(t2, h[ix(k + 1, j, ldh)]);
                    h[ix(k, j, ldh)] = h[ix(k, j, ldh)] - sum;
                    h[ix(k + 1, j, ldh)] = h[ix(k + 1, j, ldh)] - sum * v2;
                }
                for j in i1..=i.min(k + 2) {
                    let sum = t1 * h[ix(j, k, ldh)]
                        + Cplx::real_mul(t2, h[ix(j, k + 1, ldh)]);
                    h[ix(j, k, ldh)] = h[ix(j, k, ldh)] - sum;
                    h[ix(j, k + 1, ldh)] =
                        h[ix(j, k + 1, ldh)] - sum * v2.conj();
                }
                if wantz {
                    for j in iloz..=ihiz {
                        let sum = t1 * z[ix(j, k, ldz)]
                            + Cplx::real_mul(t2, z[ix(j, k + 1, ldz)]);
                        z[ix(j, k, ldz)] = z[ix(j, k, ldz)] - sum;
                        z[ix(j, k + 1, ldz)] =
                            z[ix(j, k + 1, ldz)] - sum * v2.conj();
                    }
                }
                if k == m && m > l {
                    let mut temp = ONE - t1;
                    temp = temp.div_real(crmath::abs_c(temp));
                    h[ix(m + 1, m, ldh)] = h[ix(m + 1, m, ldh)] * temp.conj();
                    if m + 2 <= i {
                        h[ix(m + 2, m + 1, ldh)] =
                            h[ix(m + 2, m + 1, ldh)] * temp;
                    }
                    for j in m..=i {
                        if j != m + 1 {
                            if i2 > j {
                                zscal(
                                    i2 - j,
                                    temp,
                                    &mut h[ix(j, j + 1, ldh)..],
                                    ldh,
                                );
                            }
                            zscal(
                                j - i1,
                                temp.conj(),
                                &mut h[ix(i1, j, ldh)..],
                                1,
                            );
                            if wantz {
                                zscal(
                                    nz,
                                    temp.conj(),
                                    &mut z[ix(iloz, j, ldz)..],
                                    1,
                                );
                            }
                        }
                    }
                }
            }
            let temp = h[ix(i, i - 1, ldh)];
            if temp.im != 0.0 {
                let rtemp = crmath::abs_c(temp);
                h[ix(i, i - 1, ldh)] = Cplx::from_real(rtemp);
                let temp_n = temp.div_real(rtemp);
                if i2 > i {
                    zscal(
                        i2 - i,
                        temp_n.conj(),
                        &mut h[ix(i, i + 1, ldh)..],
                        ldh,
                    );
                }
                zscal(i - i1, temp_n, &mut h[ix(i1, i, ldh)..], 1);
                if wantz {
                    zscal(nz, temp_n, &mut z[ix(iloz, i, ldz)..], 1);
                }
            }
        }
        if !split {
            return i;
        }
        w[i - 1] = h[ix(i, i, ldh)];
        kdefl = 0;
        if l == 1 {
            break;
        }
        i = l - 1;
    }
    0
}

/// `ZHSEQR` (`SRC/zhseqr.f`): compute eigenvalues and optionally the Schur
/// form and Schur vectors of an upper Hessenberg `H`: `ZLAHQR` for
/// `n <= NMIN = 75`, the multishift `ZLAQR0` otherwise, and `ZLAQR0` again
/// on the unconverged part when `ZLAHQR` fails (`zhseqr.f:437-479`).
/// `lwork = -1` is a workspace query. Returns `(WORK(1), INFO)`.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream's argument checks.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_wrap)]
pub fn zhseqr(
    job: u8,
    compz: u8,
    n: usize,
    ilo: usize,
    ihi: usize,
    h: &mut [Cplx],
    ldh: usize,
    w: &mut [Cplx],
    z: &mut [Cplx],
    ldz: usize,
    lwork: isize,
) -> Result<(Cplx, usize), LapackError> {
    // zhseqr.f:358-381
    let wantt = lsame(job, b'S');
    let initz = lsame(compz, b'I');
    let wantz = initz || lsame(compz, b'V');
    let mut work1 = (n.max(1)) as f64;
    let lquery = lwork == -1;
    if !lsame(job, b'E') && !wantt {
        return Err(bad("ZHSEQR", -1));
    }
    if !lsame(compz, b'N') && !wantz {
        return Err(bad("ZHSEQR", -2));
    }
    if ilo < 1 || ilo > n.max(1) {
        return Err(bad("ZHSEQR", -4));
    }
    if ihi < ilo.min(n) || ihi > n {
        return Err(bad("ZHSEQR", -5));
    }
    if ldh < n.max(1) {
        return Err(bad("ZHSEQR", -7));
    }
    if ldz < 1 || (wantz && ldz < n.max(1)) {
        return Err(bad("ZHSEQR", -10));
    }
    if lwork < (n.max(1) as isize) && !lquery {
        return Err(bad("ZHSEQR", -12));
    }
    if n == 0 {
        return Ok((Cplx::from_real(work1), 0));
    }
    if lquery {
        // zhseqr.f:400-406
        let (lw, _) = zlaqr0(
            true, wantt, wantz, n, ilo, ihi, h, ldh, w, ilo, ihi, z, ldz, -1,
        )?;
        work1 = fmax(lw as f64, (n.max(1)) as f64);
        return Ok((Cplx::from_real(work1), 0));
    }
    // Eigenvalues isolated by ZGEBAL (zhseqr.f:412-415)
    if ilo > 1 {
        zcopy(ilo - 1, h, ldh + 1, w, 1);
    }
    if ihi < n {
        zcopy(
            n - ihi,
            &h[ix(ihi + 1, ihi + 1, ldh)..],
            ldh + 1,
            &mut w[ihi..],
            1,
        );
    }
    // zhseqr.f:419-427
    if initz {
        zlaset(b'A', n, n, ZERO, ONE, z, ldz);
    }
    if ilo == ihi {
        w[ilo - 1] = h[ix(ilo, ilo, ldh)];
        return Ok((Cplx::from_real(work1), 0));
    }
    // NMIN = MAX(NTINY, ILAENV(12, 'ZHSEQR')) = 75 (zhseqr.f:431-433)
    let nmin = NTINY.max(NMIN75);
    let mut info;
    if n > nmin {
        // zhseqr.f:438-439
        let lw;
        (lw, info) = zlaqr0(
            true, wantt, wantz, n, ilo, ihi, h, ldh, w, ilo, ihi, z, ldz, lwork,
        )?;
        work1 = lw as f64;
    } else {
        // zhseqr.f:444-445
        info = zlahqr(wantt, wantz, n, ilo, ihi, h, ldh, w, ilo, ihi, z, ldz);
        if info > 0 {
            // Rare ZLAHQR failure: ZLAQR0 on the unconverged rows
            // (zhseqr.f:452-477).
            let kbot = info;
            if n >= NL {
                let lw;
                (lw, info) = zlaqr0(
                    true, wantt, wantz, n, ilo, kbot, h, ldh, w, ilo, ihi, z,
                    ldz, lwork,
                )?;
                work1 = lw as f64;
            } else {
                // HL(NL, NL) and WORKL(NL) are locals. HL is copied in and
                // zero-padded; its entries below the subdiagonal that stay
                // unset are ZLAQR0 scratch, written before they are read.
                let mut hl = vec![ZERO; NL * NL];
                zlacpy(b'A', n, n, h, ldh, &mut hl, NL);
                hl[ix(n + 1, n, NL)] = ZERO;
                zlaset(
                    b'A',
                    NL,
                    NL - n,
                    ZERO,
                    ZERO,
                    &mut hl[ix(1, n + 1, NL)..],
                    NL,
                );
                (_, info) = zlaqr0(
                    true,
                    wantt,
                    wantz,
                    NL,
                    ilo,
                    kbot,
                    &mut hl,
                    NL,
                    w,
                    ilo,
                    ihi,
                    z,
                    ldz,
                    NL as isize,
                )?;
                if wantt || info != 0 {
                    zlacpy(b'A', n, n, &hl, NL, h, ldh);
                }
            }
        }
    }
    // Clear out the trash (zhseqr.f:483-484)
    if (wantt || info != 0) && n > 2 {
        zlaset(b'L', n - 2, n - 2, ZERO, ZERO, &mut h[ix(3, 1, ldh)..], ldh);
    }
    // zhseqr.f:489-490
    work1 = fmax((n.max(1)) as f64, work1);
    Ok((Cplx::from_real(work1), info))
}

/// `ZLATRS` (`SRC/zlatrs.f`): solve triangular system `op(A)*x = scale*b`
/// avoiding overflow. Returns `scale`.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] on invalid options or dimensions.
#[allow(clippy::too_many_lines, clippy::float_cmp, clippy::cast_precision_loss)]
pub fn zlatrs(
    uplo: u8,
    trans: u8,
    diag: u8,
    normin: u8,
    n: usize,
    a: &[Cplx],
    lda: usize,
    x: &mut [Cplx],
    cnorm: &mut [f64],
) -> Result<f64, LapackError> {
    let upper = lsame(uplo, b'U');
    let notran = lsame(trans, b'N');
    let tran_t = lsame(trans, b'T');
    let nounit = lsame(diag, b'N');
    let normin_y = lsame(normin, b'Y');
    let normin_n = lsame(normin, b'N');
    if !upper && !lsame(uplo, b'L') {
        return Err(bad("ZLATRS", -1));
    }
    if !notran && !tran_t && !lsame(trans, b'C') {
        return Err(bad("ZLATRS", -2));
    }
    if !nounit && !lsame(diag, b'U') {
        return Err(bad("ZLATRS", -3));
    }
    if !normin_y && !normin_n {
        return Err(bad("ZLATRS", -4));
    }
    if lda < n.max(1) {
        return Err(bad("ZLATRS", -7));
    }
    let mut scale = 1.0_f64;
    if n == 0 {
        return Ok(scale);
    }

    let smlnum = dlamch::SFMIN / dlamch::PREC;
    let bignum = 1.0 / smlnum;

    if normin_n {
        if upper {
            for j in 1..=n {
                cnorm[j - 1] = dzasum(j - 1, &a[ix(1, j, lda)..], 1);
            }
        } else {
            for j in 1..n {
                cnorm[j - 1] = dzasum(n - j, &a[ix(j + 1, j, lda)..], 1);
            }
            cnorm[n - 1] = 0.0;
        }
    }

    let imax = idamax(n, cnorm, 1);
    let mut tmax = cnorm[imax - 1];
    let mut tscal;
    if tmax <= bignum * 0.5 {
        tscal = 1.0;
    } else if tmax <= dlamch::RMAX {
        tscal = 0.5 / (smlnum * tmax);
        dscal(n, tscal, cnorm, 1);
    } else {
        tmax = 0.0;
        if upper {
            for j in 2..=n {
                for i in 1..j {
                    tmax = fmax(
                        tmax,
                        fmax(
                            a[ix(i, j, lda)].re.abs(),
                            a[ix(i, j, lda)].im.abs(),
                        ),
                    );
                }
            }
        } else {
            for j in 1..n {
                for i in j + 1..=n {
                    tmax = fmax(
                        tmax,
                        fmax(
                            a[ix(i, j, lda)].re.abs(),
                            a[ix(i, j, lda)].im.abs(),
                        ),
                    );
                }
            }
        }
        if tmax <= dlamch::RMAX {
            tscal = 1.0 / (smlnum * tmax);
            for j in 1..=n {
                if cnorm[j - 1] <= dlamch::RMAX {
                    cnorm[j - 1] *= tscal;
                } else {
                    tscal *= 2.0;
                    cnorm[j - 1] = 0.0;
                    if upper {
                        for i in 1..j {
                            // `zlatrs.o:0x7f1-0x7f5`, `:0x1ab2-0x1ab6`:
                            // `CABS2*TSCAL`, then `CNORM + term` (#1606).
                            cnorm[j - 1] = f_add_mesa(
                                cnorm[j - 1],
                                f_mul_mesa(cabs2(a[ix(i, j, lda)]), tscal),
                            );
                        }
                    } else {
                        for i in j + 1..=n {
                            // `zlatrs.o:0x7f1-0x7f5`, `:0x1ab2-0x1ab6`:
                            // `CABS2*TSCAL`, then `CNORM + term` (#1606).
                            cnorm[j - 1] = f_add_mesa(
                                cnorm[j - 1],
                                f_mul_mesa(cabs2(a[ix(i, j, lda)]), tscal),
                            );
                        }
                    }
                    tscal *= 0.5;
                }
            }
        } else {
            ztrsv(uplo, trans, diag, n, a, lda, x, 1)?;
            return Ok(scale);
        }
    }

    let mut xmax = 0.0_f64;
    for v in &x[..n] {
        xmax = fmax(xmax, cabs2(*v));
    }
    let mut xbnd = xmax;

    let jfirst: usize;
    let jlast: usize;
    let jstep: isize;
    if notran {
        if upper {
            jfirst = n;
            jlast = 1;
            jstep = -1;
        } else {
            jfirst = 1;
            jlast = n;
            jstep = 1;
        }
    } else if upper {
        jfirst = 1;
        jlast = n;
        jstep = 1;
    } else {
        jfirst = n;
        jlast = 1;
        jstep = -1;
    }

    let mut grow;
    if tscal != 1.0 {
        grow = 0.0;
    } else if notran {
        if nounit {
            // `MAX(XBND, SMLNUM)` keeps SMLNUM as the `maxsd` destination
            // (`zlatrs.o:0x1290`, `:0x1535`), so a NaN XBND passes through.
            grow = f_div_mesa(0.5, fmax(smlnum, xbnd));
            xbnd = grow;
            let mut j = jfirst as isize;
            let end = jlast as isize;
            let mut left_early = false;
            while (jstep > 0 && j <= end) || (jstep < 0 && j >= end) {
                if grow <= smlnum {
                    // zlatrs.f:472 (`GO TO 60` skips `GROW = XBND`)
                    left_early = true;
                    break;
                }
                let ju = j.cast_unsigned();
                let tjj = dcabs1(a[ix(ju, ju, lda)]);
                if tjj >= smlnum {
                    // `zlatrs.o:0x1329-0x1333`
                    xbnd = fmin(xbnd, f_mul_mesa(fmin(1.0, tjj), grow));
                } else {
                    xbnd = 0.0;
                }
                // `zlatrs.o:0x133e-0x1353`: CNORM(J) is the `addsd`
                // destination, then `GROW*(TJJ/sum)` (#1606).
                let sum = f_add_mesa(cnorm[ju - 1], tjj);
                if sum >= smlnum {
                    grow = f_mul_mesa(grow, f_div_mesa(tjj, sum));
                } else {
                    grow = 0.0;
                }
                j += jstep;
            }
            // zlatrs.f:501: reached only when the loop runs to its end
            // (`zlatrs.o:0x2af4`).
            if !left_early {
                grow = xbnd;
            }
        } else {
            // `zlatrs.o:0x13c7`/`0x14f4` (SMLNUM the `maxsd` destination)
            // and `:0x2ca5`/`0x2927` (ONE the `minsd` destination).
            grow = fmin(1.0, f_div_mesa(0.5, fmax(smlnum, xbnd)));
            let mut j = jfirst as isize;
            let end = jlast as isize;
            while (jstep > 0 && j <= end) || (jstep < 0 && j >= end) {
                if grow <= smlnum {
                    break;
                }
                let ju = j.cast_unsigned();
                // `zlatrs.o:0x2980-0x29a0`
                grow = f_mul_mesa(
                    grow,
                    f_div_mesa(1.0, f_add_mesa(1.0, cnorm[ju - 1])),
                );
                j += jstep;
            }
        }
    } else if nounit {
        // `zlatrs.o:0x13c7` (SMLNUM the `maxsd` destination, #1606)
        grow = f_div_mesa(0.5, fmax(smlnum, xbnd));
        xbnd = grow;
        let mut j = jfirst as isize;
        let end = jlast as isize;
        let mut left_early = false;
        while (jstep > 0 && j <= end) || (jstep < 0 && j >= end) {
            if grow <= smlnum {
                // zlatrs.f:556 (`GO TO 90` skips `GROW = MIN(GROW, XBND)`)
                left_early = true;
                break;
            }
            let ju = j.cast_unsigned();
            // `zlatrs.o:0x148e-0x14b8`
            let xj = f_add_mesa(1.0, cnorm[ju - 1]);
            grow = fmin(grow, f_div_mesa(xbnd, xj));
            let tjj = dcabs1(a[ix(ju, ju, lda)]);
            if tjj >= smlnum {
                if xj > tjj {
                    // `zlatrs.o:0x145e-0x1462`
                    xbnd = f_mul_mesa(xbnd, f_div_mesa(tjj, xj));
                }
            } else {
                xbnd = 0.0;
            }
            j += jstep;
        }
        if !left_early {
            // zlatrs.f:579, XBND the `minsd` destination (`zlatrs.o:0x1b2a`)
            grow = fmin(xbnd, grow);
        }
    } else {
        // `zlatrs.o:0x13c7`/`0x14f4` (SMLNUM the `maxsd` destination) and
        // `:0x2c81`/`0x27d9` (HALF/MAX the `minsd` destination, #1606).
        grow = fmin(f_div_mesa(0.5, fmax(smlnum, xbnd)), 1.0);
        let mut j = jfirst as isize;
        let end = jlast as isize;
        while (jstep > 0 && j <= end) || (jstep < 0 && j >= end) {
            if grow <= smlnum {
                break;
            }
            let ju = j.cast_unsigned();
            // `zlatrs.o:0x2840-0x2854`
            grow = f_div_mesa(grow, f_add_mesa(1.0, cnorm[ju - 1]));
            j += jstep;
        }
    }

    if grow * tscal > smlnum {
        ztrsv(uplo, trans, diag, n, a, lda, x, 1)?;
    } else {
        if xmax > bignum * 0.5 {
            scale = (bignum * 0.5) / xmax;
            zdscal(n, scale, x, 1);
            xmax = bignum;
        } else {
            xmax *= 2.0;
        }
        // SCALE*REC keeps SCALE and XMAX*REC keeps REC as the `mulsd`
        // destination (`zlatrs.o:0x173d-0x1741`, `:0x1c2a-0x1c2e`,
        // `:0x1e27-0x1e31`), SCALE*HALF keeps HALF (`:0x1697`) and REC*HALF
        // keeps REC (`:0x1840`, `:0xe40`) (#1606).
        let mut j = jfirst as isize;
        let end = jlast as isize;
        if notran {
            while (jstep > 0 && j <= end) || (jstep < 0 && j >= end) {
                let ju = j.cast_unsigned();
                let mut xj = dcabs1(x[ju - 1]);
                let mut skip_diag = false;
                let tjjs;
                if nounit {
                    tjjs = Cplx::real_mul(tscal, a[ix(ju, ju, lda)]);
                } else {
                    tjjs = Cplx::from_real(tscal);
                    if tscal == 1.0 {
                        skip_diag = true;
                    }
                }
                if !skip_diag {
                    let tjj = dcabs1(tjjs);
                    if tjj > smlnum {
                        if tjj < 1.0 && xj > tjj * bignum {
                            let rec = f_div_mesa(1.0, xj);
                            zdscal(n, rec, x, 1);
                            scale = f_mul_mesa(scale, rec);
                            xmax = f_mul_mesa(rec, xmax);
                        }
                        x[ju - 1] = zladiv(x[ju - 1], tjjs);
                        xj = dcabs1(x[ju - 1]);
                    } else if tjj > 0.0 {
                        if xj > tjj * bignum {
                            let mut rec = (tjj * bignum) / xj;
                            if cnorm[ju - 1] > 1.0 {
                                rec /= cnorm[ju - 1];
                            }
                            zdscal(n, rec, x, 1);
                            scale = f_mul_mesa(scale, rec);
                            xmax = f_mul_mesa(rec, xmax);
                        }
                        x[ju - 1] = zladiv(x[ju - 1], tjjs);
                        xj = dcabs1(x[ju - 1]);
                    } else {
                        for i in 0..n {
                            x[i] = ZERO;
                        }
                        x[ju - 1] = ONE;
                        xj = 1.0;
                        scale = 0.0;
                        xmax = 0.0;
                    }
                }
                if xj > 1.0 {
                    let mut rec = f_div_mesa(1.0, xj);
                    if cnorm[ju - 1] > (bignum - xmax) * rec {
                        rec = f_mul_mesa(rec, 0.5);
                        zdscal(n, rec, x, 1);
                        scale = f_mul_mesa(scale, rec);
                    }
                } else if xj * cnorm[ju - 1] > (bignum - xmax) {
                    zdscal(n, 0.5, x, 1);
                    scale = f_mul_mesa(0.5, scale);
                }
                if upper {
                    if ju > 1 {
                        let za = -Cplx::real_mul(tscal, x[ju - 1]);
                        let col =
                            a[ix(1, ju, lda)..ix(ju - 1, ju, lda) + 1].to_vec();
                        zaxpy(ju - 1, za, &col, 1, x, 1);
                        let i = izamax(ju - 1, x, 1);
                        xmax = dcabs1(x[i - 1]);
                    }
                } else if ju < n {
                    let za = -Cplx::real_mul(tscal, x[ju - 1]);
                    zaxpy(
                        n - ju,
                        za,
                        &a[ix(ju + 1, ju, lda)..],
                        1,
                        &mut x[ju..],
                        1,
                    );
                    let i = ju + izamax(n - ju, &x[ju..], 1);
                    xmax = dcabs1(x[i - 1]);
                }
                j += jstep;
            }
        } else {
            while (jstep > 0 && j <= end) || (jstep < 0 && j >= end) {
                let ju = j.cast_unsigned();
                let mut xj = dcabs1(x[ju - 1]);
                let mut uscal = Cplx::from_real(tscal);
                // `zlatrs.o:0x116a-0x1178`: ONE is the `maxsd` destination.
                let mut rec = f_div_mesa(1.0, fmax(1.0, xmax));
                let mut tjjs = if nounit {
                    let d = if tran_t {
                        a[ix(ju, ju, lda)]
                    } else {
                        a[ix(ju, ju, lda)].conj()
                    };
                    Cplx::real_mul(tscal, d)
                } else {
                    Cplx::from_real(tscal)
                };
                if cnorm[ju - 1] > (bignum - xj) * rec {
                    rec = f_mul_mesa(rec, 0.5);
                    let tjj = dcabs1(tjjs);
                    if tjj > 1.0 {
                        // `zlatrs.o:0xece-0xee2`: REC*TJJ is the `minsd` destination.
                        rec = fmin(f_mul_mesa(rec, tjj), 1.0);
                        uscal = zladiv(uscal, tjjs);
                    }
                    if rec < 1.0 {
                        zdscal(n, rec, x, 1);
                        scale = f_mul_mesa(scale, rec);
                        xmax = f_mul_mesa(rec, xmax);
                    }
                }
                let mut csumj = ZERO;
                if uscal.feq(ONE) {
                    if upper {
                        csumj = if tran_t {
                            zdotu(ju - 1, &a[ix(1, ju, lda)..], 1, x, 1)
                        } else {
                            zdotc(ju - 1, &a[ix(1, ju, lda)..], 1, x, 1)
                        };
                    } else if ju < n {
                        csumj = if tran_t {
                            zdotu(
                                n - ju,
                                &a[ix(ju + 1, ju, lda)..],
                                1,
                                &x[ju..],
                                1,
                            )
                        } else {
                            zdotc(
                                n - ju,
                                &a[ix(ju + 1, ju, lda)..],
                                1,
                                &x[ju..],
                                1,
                            )
                        };
                    }
                } else if upper {
                    for i in 1..ju {
                        let aij = if tran_t {
                            a[ix(i, ju, lda)]
                        } else {
                            a[ix(i, ju, lda)].conj()
                        };
                        csumj = csumj + (aij * uscal) * x[i - 1];
                    }
                } else if ju < n {
                    for i in ju + 1..=n {
                        let aij = if tran_t {
                            a[ix(i, ju, lda)]
                        } else {
                            a[ix(i, ju, lda)].conj()
                        };
                        csumj = csumj + (aij * uscal) * x[i - 1];
                    }
                }
                if uscal.feq(Cplx::from_real(tscal)) {
                    x[ju - 1] = x[ju - 1] - csumj;
                    xj = dcabs1(x[ju - 1]);
                    let mut skip = false;
                    if nounit {
                        let d = if tran_t {
                            a[ix(ju, ju, lda)]
                        } else {
                            a[ix(ju, ju, lda)].conj()
                        };
                        tjjs = Cplx::real_mul(tscal, d);
                    } else {
                        tjjs = Cplx::from_real(tscal);
                        if tscal == 1.0 {
                            skip = true;
                        }
                    }
                    if !skip {
                        let tjj = dcabs1(tjjs);
                        if tjj > smlnum {
                            if tjj < 1.0 && xj > tjj * bignum {
                                let rec = f_div_mesa(1.0, xj);
                                zdscal(n, rec, x, 1);
                                scale = f_mul_mesa(scale, rec);
                                xmax = f_mul_mesa(rec, xmax);
                            }
                            x[ju - 1] = zladiv(x[ju - 1], tjjs);
                        } else if tjj > 0.0 {
                            if xj > tjj * bignum {
                                let rec = (tjj * bignum) / xj;
                                zdscal(n, rec, x, 1);
                                scale = f_mul_mesa(scale, rec);
                                xmax = f_mul_mesa(rec, xmax);
                            }
                            x[ju - 1] = zladiv(x[ju - 1], tjjs);
                        } else {
                            for i in 0..n {
                                x[i] = ZERO;
                            }
                            x[ju - 1] = ONE;
                            scale = 0.0;
                            xmax = 0.0;
                        }
                    }
                } else {
                    x[ju - 1] = zladiv(x[ju - 1], tjjs) - csumj;
                }
                // `zlatrs.o:0x10dc`: CABS1(X(J)) is the `maxsd` destination.
                xmax = fmax(dcabs1(x[ju - 1]), xmax);
                j += jstep;
            }
        }
        scale = f_div_mesa(scale, tscal);
    }

    if tscal != 1.0 {
        dscal(n, 1.0 / tscal, cnorm, 1);
    }
    Ok(scale)
}

/// `ZTREVC3` (`SRC/ztrevc3.f`, SDK CRMATH build with `dcmplx`): compute
/// eigenvectors of complex upper triangular matrix `T`. Returns `(nout, work1)`.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] on invalid options or sizes.
#[allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap
)]
pub fn ztrevc3(
    side: u8,
    howmny: u8,
    select: &[bool],
    n: usize,
    t: &mut [Cplx],
    ldt: usize,
    vl: &mut [Cplx],
    ldvl: usize,
    vr: &mut [Cplx],
    ldvr: usize,
    mm: usize,
    lwork: isize,
) -> Result<(usize, Cplx), LapackError> {
    const NBMIN: usize = 8;
    let bothv = lsame(side, b'B');
    let rightv = lsame(side, b'R') || bothv;
    let leftv = lsame(side, b'L') || bothv;
    let allv = lsame(howmny, b'A');
    let over = lsame(howmny, b'B');
    let somev = lsame(howmny, b'S');
    if !rightv && !leftv {
        return Err(bad("ZTREVC3", -1));
    }
    if !allv && !over && !somev {
        return Err(bad("ZTREVC3", -2));
    }
    if ldt < n.max(1) {
        return Err(bad("ZTREVC3", -6));
    }
    if ldvl < 1 || (leftv && ldvl < n) {
        return Err(bad("ZTREVC3", -8));
    }
    if ldvr < 1 || (rightv && ldvr < n) {
        return Err(bad("ZTREVC3", -10));
    }
    let lquery = lwork == -1;
    if !lquery && lwork < ((2 * n).max(1) as isize) {
        return Err(bad("ZTREVC3", -14));
    }
    let m = if somev {
        select[..n].iter().filter(|&&b| b).count()
    } else {
        n
    };
    if mm < m {
        return Err(bad("ZTREVC3", -11));
    }
    let maxwrk = Cplx::from_real(1.max(n + 2 * n * NB64) as f64);
    if lquery || n == 0 {
        return Ok((m, maxwrk));
    }

    let lwork_u = lwork.cast_unsigned();
    let nb = if over && lwork_u >= n + 2 * n * NBMIN {
        ((lwork_u - n) / (2 * n)).min(128)
    } else {
        1
    };
    let mut work = vec![ZERO; n * (1 + 2 * nb.max(1))];
    let mut rwork = vec![0.0_f64; n];

    let unfl = dlamch::SFMIN;
    let ulp = dlamch::PREC;
    let smlnum = unfl * ((n as f64) / ulp);

    for i in 1..=n {
        work[i - 1] = t[ix(i, i, ldt)];
    }
    rwork[0] = 0.0;
    for j in 2..=n {
        rwork[j - 1] = dzasum(j - 1, &t[ix(1, j, ldt)..], 1);
    }

    if rightv {
        let mut iv = nb;
        let mut is_col = m;
        for ki in (1..=n).rev() {
            if somev && !select[ki - 1] {
                continue;
            }
            let smin = fmax(ulp * dcabs1(t[ix(ki, ki, ldt)]), smlnum);
            work[ki - 1 + iv * n] = ONE;
            for k in 1..ki {
                work[k - 1 + iv * n] = -t[ix(k, ki, ldt)];
            }
            for k in 1..ki {
                t[ix(k, k, ldt)] = t[ix(k, k, ldt)] - t[ix(ki, ki, ldt)];
                if dcabs1(t[ix(k, k, ldt)]) < smin {
                    t[ix(k, k, ldt)] = Cplx::from_real(smin);
                }
            }
            if ki > 1 {
                let scale = zlatrs(
                    b'U',
                    b'N',
                    b'N',
                    b'Y',
                    ki - 1,
                    t,
                    ldt,
                    &mut work[iv * n..],
                    &mut rwork,
                )?;
                work[ki - 1 + iv * n] = Cplx::from_real(scale);
            }
            if !over {
                zcopy(
                    ki,
                    &work[iv * n..],
                    1,
                    &mut vr[ix(1, is_col, ldvr)..],
                    1,
                );
                let ii = izamax(ki, &vr[ix(1, is_col, ldvr)..], 1);
                let remax = 1.0 / dcabs1(vr[ix(ii, is_col, ldvr)]);
                zdscal(ki, remax, &mut vr[ix(1, is_col, ldvr)..], 1);
                for k in ki + 1..=n {
                    vr[ix(k, is_col, ldvr)] = ZERO;
                }
            } else if nb == 1 {
                if ki > 1 {
                    let c_off = ix(1, ki, ldvr);
                    let (vr_head, vr_col) = vr.split_at_mut(c_off);
                    zgemv(
                        b'N',
                        n,
                        ki - 1,
                        ONE,
                        vr_head,
                        ldvr,
                        &work[iv * n..],
                        1,
                        work[ki - 1 + iv * n],
                        vr_col,
                        1,
                    )?;
                }
                let ii = izamax(n, &vr[ix(1, ki, ldvr)..], 1);
                let remax = 1.0 / dcabs1(vr[ix(ii, ki, ldvr)]);
                zdscal(n, remax, &mut vr[ix(1, ki, ldvr)..], 1);
            } else {
                for k in ki + 1..=n {
                    work[k - 1 + iv * n] = ZERO;
                }
                if iv == 1 || ki == 1 {
                    let (w_in, w_out) = work.split_at_mut((nb + iv) * n);
                    zgemm(
                        b'N',
                        b'N',
                        n,
                        nb - iv + 1,
                        ki + nb - iv,
                        ONE,
                        vr,
                        ldvr,
                        &w_in[iv * n..],
                        n,
                        ZERO,
                        w_out,
                        n,
                    )?;
                    for k in iv..=nb {
                        let ii = izamax(n, &work[(nb + k) * n..], 1);
                        let remax = 1.0 / dcabs1(work[ii - 1 + (nb + k) * n]);
                        zdscal(n, remax, &mut work[(nb + k) * n..], 1);
                    }
                    zlacpy(
                        b'F',
                        n,
                        nb - iv + 1,
                        &work[(nb + iv) * n..],
                        n,
                        &mut vr[ix(1, ki, ldvr)..],
                        ldvr,
                    );
                    iv = nb;
                } else {
                    iv -= 1;
                }
            }
            for k in 1..ki {
                t[ix(k, k, ldt)] = work[k - 1];
            }
            is_col = is_col.saturating_sub(1);
        }
    }

    if leftv {
        let mut iv = 1_usize;
        let mut is_col = 1_usize;
        for ki in 1..=n {
            if somev && !select[ki - 1] {
                continue;
            }
            let smin = fmax(ulp * dcabs1(t[ix(ki, ki, ldt)]), smlnum);
            work[ki - 1 + iv * n] = ONE;
            for k in ki + 1..=n {
                work[k - 1 + iv * n] = -t[ix(ki, k, ldt)].conj();
            }
            for k in ki + 1..=n {
                t[ix(k, k, ldt)] = t[ix(k, k, ldt)] - t[ix(ki, ki, ldt)];
                if dcabs1(t[ix(k, k, ldt)]) < smin {
                    t[ix(k, k, ldt)] = Cplx::from_real(smin);
                }
            }
            if ki < n {
                let scale = zlatrs(
                    b'U',
                    b'C',
                    b'N',
                    b'Y',
                    n - ki,
                    &t[ix(ki + 1, ki + 1, ldt)..],
                    ldt,
                    &mut work[ki + iv * n..],
                    &mut rwork,
                )?;
                work[ki - 1 + iv * n] = Cplx::from_real(scale);
            }
            if !over {
                zcopy(
                    n - ki + 1,
                    &work[ki - 1 + iv * n..],
                    1,
                    &mut vl[ix(ki, is_col, ldvl)..],
                    1,
                );
                let ii =
                    izamax(n - ki + 1, &vl[ix(ki, is_col, ldvl)..], 1) + ki - 1;
                let remax = 1.0 / dcabs1(vl[ix(ii, is_col, ldvl)]);
                zdscal(n - ki + 1, remax, &mut vl[ix(ki, is_col, ldvl)..], 1);
                for k in 1..ki {
                    vl[ix(k, is_col, ldvl)] = ZERO;
                }
            } else if nb == 1 {
                if ki < n {
                    let c_off = ix(1, ki, ldvl);
                    let (vl_col, vl_tail) = vl[c_off..].split_at_mut(ldvl);
                    zgemv(
                        b'N',
                        n,
                        n - ki,
                        ONE,
                        vl_tail,
                        ldvl,
                        &work[ki + iv * n..],
                        1,
                        work[ki - 1 + iv * n],
                        vl_col,
                        1,
                    )?;
                }
                let ii = izamax(n, &vl[ix(1, ki, ldvl)..], 1);
                let remax = 1.0 / dcabs1(vl[ix(ii, ki, ldvl)]);
                zdscal(n, remax, &mut vl[ix(1, ki, ldvl)..], 1);
            } else {
                for k in 1..ki {
                    work[k - 1 + iv * n] = ZERO;
                }
                if iv == nb || ki == n {
                    let (w_in, w_out) = work.split_at_mut((nb + 1) * n);
                    zgemm(
                        b'N',
                        b'N',
                        n,
                        iv,
                        n - ki + iv,
                        ONE,
                        &vl[ix(1, ki - iv + 1, ldvl)..],
                        ldvl,
                        &w_in[ki - iv + n..],
                        n,
                        ZERO,
                        w_out,
                        n,
                    )?;
                    for k in 1..=iv {
                        let ii = izamax(n, &work[(nb + k) * n..], 1);
                        let remax = 1.0 / dcabs1(work[ii - 1 + (nb + k) * n]);
                        zdscal(n, remax, &mut work[(nb + k) * n..], 1);
                    }
                    zlacpy(
                        b'F',
                        n,
                        iv,
                        &work[(nb + 1) * n..],
                        n,
                        &mut vl[ix(1, ki - iv + 1, ldvl)..],
                        ldvl,
                    );
                    iv = 1;
                } else {
                    iv += 1;
                }
            }
            for k in ki + 1..=n {
                t[ix(k, k, ldt)] = work[k - 1];
            }
            is_col += 1;
        }
    }
    Ok((m, maxwrk))
}

fn normalize_c_eigenvectors(
    n: usize,
    v: &mut [Cplx],
    ldv: usize,
    rwork: &mut [f64],
) {
    for i in 1..=n {
        let scl = 1.0 / dznrm2(n, &v[ix(1, i, ldv)..], 1);
        zdscal(n, scl, &mut v[ix(1, i, ldv)..], 1);
        for k in 1..=n {
            let z = v[ix(k, i, ldv)];
            rwork[k - 1] = z.re * z.re + z.im * z.im;
        }
        let k = idamax(n, rwork, 1);
        let tmp = v[ix(k, i, ldv)].conj().div_real(rwork[k - 1].sqrt());
        zscal(n, tmp, &mut v[ix(1, i, ldv)..], 1);
        v[ix(k, i, ldv)] = Cplx::new(v[ix(k, i, ldv)].re, 0.0);
    }
}

/// `ZGEEV` (`SRC/zgeev.f`): compute eigenvalues and (optionally) left/right
/// eigenvectors of a complex `n x n` matrix `A`.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream, or the errors of its callees.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_wrap)]
pub fn zgeev(
    jobvl: u8,
    jobvr: u8,
    n: usize,
    a: &mut [Cplx],
    lda: usize,
    vl: &mut [Cplx],
    ldvl: usize,
    vr: &mut [Cplx],
    ldvr: usize,
    lwork: usize,
) -> Result<Zgeev, LapackError> {
    let wantvl = lsame(jobvl, b'V');
    let wantvr = lsame(jobvr, b'V');
    if !wantvl && !lsame(jobvl, b'N') {
        return Err(bad("ZGEEV ", -1));
    }
    if !wantvr && !lsame(jobvr, b'N') {
        return Err(bad("ZGEEV ", -2));
    }
    if lda < n.max(1) {
        return Err(bad("ZGEEV ", -5));
    }
    if ldvl < 1 || (wantvl && ldvl < n) {
        return Err(bad("ZGEEV ", -8));
    }
    if ldvr < 1 || (wantvr && ldvr < n) {
        return Err(bad("ZGEEV ", -10));
    }
    let minwrk;
    let mut maxwrk;
    if n == 0 {
        minwrk = 1;
        maxwrk = 1;
    } else {
        maxwrk = n + n * NB32;
        minwrk = 2 * n;
        if wantvl || wantvr {
            maxwrk = maxwrk.max(n + (n - 1) * NB32);
            maxwrk = maxwrk.max(n + 1.max(n + 2 * n * NB64));
        }
        // HSWORK from the ZHSEQR workspace query (zgeev.f:275-292)
        let (hsw, _) = if wantvl {
            zhseqr(b'S', b'V', n, 1, n, a, lda, &mut [], vl, ldvl, -1)?
        } else if wantvr {
            zhseqr(b'S', b'V', n, 1, n, a, lda, &mut [], vr, ldvr, -1)?
        } else {
            zhseqr(b'E', b'N', n, 1, n, a, lda, &mut [], vr, ldvr, -1)?
        };
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let hswork = hsw.re as usize;
        maxwrk = maxwrk.max(hswork).max(minwrk);
    }
    if lwork < minwrk {
        return Err(bad("ZGEEV ", -12));
    }
    let work1 = Cplx::from_real(maxwrk as f64);
    if n == 0 {
        return Ok(Zgeev {
            w: Vec::new(),
            work1,
            info: 0,
        });
    }

    let eps = dlamch::PREC;
    let mut smlnum = dlamch::SFMIN;
    smlnum = smlnum.sqrt() / eps;
    let bignum = 1.0 / smlnum;

    let anrm = zlange(b'M', n, n, a, lda)?;
    let mut scalea = false;
    let mut cscale = 0.0_f64;
    if anrm > 0.0 && anrm < smlnum {
        scalea = true;
        cscale = smlnum;
    } else if anrm > bignum {
        scalea = true;
        cscale = bignum;
    }
    if scalea {
        zlascl_g(anrm, cscale, n, n, a, lda)?;
    }

    let mut scale_bal = vec![0.0_f64; n];
    let (ilo, ihi) = zgebal(b'B', n, a, lda, &mut scale_bal)?;
    let mut tau = vec![ZERO; n];
    let lw_hrd = (lwork - n) as isize;
    zgehrd(n, ilo, ihi, a, lda, &mut tau, lw_hrd)?;

    let mut w = vec![ZERO; n];
    let lw_hseqr = lwork as isize;
    let side;
    let info;
    if wantvl {
        side = b'L';
        zlacpy(b'L', n, n, a, lda, vl, ldvl);
        zunghr(n, ilo, ihi, vl, ldvl, &tau, lw_hrd)?;
        (_, info) = zhseqr(
            b'S', b'V', n, ilo, ihi, a, lda, &mut w, vl, ldvl, lw_hseqr,
        )?;
        if wantvr {
            zlacpy(b'F', n, n, vl, ldvl, vr, ldvr);
        }
    } else if wantvr {
        side = b'R';
        zlacpy(b'L', n, n, a, lda, vr, ldvr);
        zunghr(n, ilo, ihi, vr, ldvr, &tau, lw_hrd)?;
        (_, info) = zhseqr(
            b'S', b'V', n, ilo, ihi, a, lda, &mut w, vr, ldvr, lw_hseqr,
        )?;
    } else {
        side = b'N';
        (_, info) = zhseqr(
            b'E', b'N', n, ilo, ihi, a, lda, &mut w, vr, ldvr, lw_hseqr,
        )?;
    }
    let eff_side = if wantvl && wantvr { b'B' } else { side };

    if info == 0 {
        if wantvl || wantvr {
            let sel = vec![false; n];
            ztrevc3(
                eff_side, b'B', &sel, n, a, lda, vl, ldvl, vr, ldvr, n,
                lw_hseqr,
            )?;
        }
        let mut rwork_norm = vec![0.0_f64; n];
        if wantvl {
            zgebak(b'B', b'L', n, ilo, ihi, &scale_bal, n, vl, ldvl)?;
            normalize_c_eigenvectors(n, vl, ldvl, &mut rwork_norm);
        }
        if wantvr {
            zgebak(b'B', b'R', n, ilo, ihi, &scale_bal, n, vr, ldvr)?;
            normalize_c_eigenvectors(n, vr, ldvr, &mut rwork_norm);
        }
    }

    if scalea {
        zlascl_g(cscale, anrm, n - info, 1, &mut w[info..], (n - info).max(1))?;
        if info > 0 && ilo > 1 {
            zlascl_g(cscale, anrm, ilo - 1, 1, &mut w, n)?;
        }
    }
    Ok(Zgeev { w, work1, info })
}

// ---------------------------------------------------------------------------
// Blocked Hessenberg reduction and the multishift QR (`ZLAQR0`) path.
//
// The `ZGEMM`, `ZTRMM` and `ZTRMV` variants below are private to this module
// (`BLAS/SRC/zgemm.f`, `ztrmm.f`, `ztrmv.f`, the SDK builds are the netlib
// objects): they cover only the operand combinations these routines call.
// ---------------------------------------------------------------------------

/// `TSIZE = LDT*NBMAX` of `ZGEHRD` and `ZUNMQR` (`NBMAX = 64`).
const TSIZE: usize = (NB64 + 1) * NB64;
/// `LDT = NBMAX + 1` of `ZGEHRD` and `ZUNMQR`.
const LDT65: usize = NB64 + 1;
/// `NTINY` of `ZHSEQR` and `ZLAQR0`/`ZLAQR4`.
const NTINY: usize = 15;
/// `NL` of `ZHSEQR` (local workspace for the `ZLAHQR` failure fallback).
const NL: usize = 49;

/// Copy the `m x n` block of `a` at `(r0, c0)` into a dense `m x n` buffer
/// (leading dimension `max(m, 1)`).
fn get_blk(
    a: &[Cplx],
    lda: usize,
    r0: usize,
    c0: usize,
    m: usize,
    n: usize,
) -> Vec<Cplx> {
    let ld = m.max(1);
    let mut b = vec![ZERO; ld * n.max(1)];
    for j in 1..=n {
        for i in 1..=m {
            b[ix(i, j, ld)] = a[ix(r0 + i - 1, c0 + j - 1, lda)];
        }
    }
    b
}

/// Write a buffer from [`get_blk`] back to the block of `a` at `(r0, c0)`.
fn put_blk(
    a: &mut [Cplx],
    lda: usize,
    r0: usize,
    c0: usize,
    m: usize,
    n: usize,
    b: &[Cplx],
) {
    let ld = m.max(1);
    for j in 1..=n {
        for i in 1..=m {
            a[ix(r0 + i - 1, c0 + j - 1, lda)] = b[ix(i, j, ld)];
        }
    }
}

/// Index of `(r, c)` for signed 1-based indices that are known to be `>= 1`.
#[inline]
#[allow(clippy::cast_sign_loss)]
fn p(r: isize, c: isize, ld: usize) -> usize {
    debug_assert!(r >= 1 && c >= 1);
    ix(r as usize, c as usize, ld)
}

/// `ZROT` (`SRC/zrot.f:128-158`) on two vectors of the same array `a`,
/// starting at offsets `ox` and `oy` with positive strides: plane rotation
/// with real cosine `c` and complex sine `s`.
pub fn zrot_in(
    n: usize,
    a: &mut [Cplx],
    ox: usize,
    incx: usize,
    oy: usize,
    incy: usize,
    c: f64,
    s: Cplx,
) {
    // zrot.o vectorizes unit-stride (+0x1c0..+0x287) vs general-stride
    // (+0x0c0..+0x170) with flipped mulpd destinations; real c widens to
    // (c, 0.0).
    if incx == 1 && incy == 1 {
        for i in 0..n {
            let cx = a[ox + i];
            let cy = a[oy + i];
            let c_cy = Cplx::new(
                f_sub_mesa(f_mul_mesa(cy.re, c), f_mul_mesa(cy.im, 0.0)),
                f_add_mesa(f_mul_mesa(cy.re, 0.0), f_mul_mesa(cy.im, c)),
            );
            let conjs_cx = Cplx::new(
                f_sub_mesa(f_mul_mesa(cx.re, s.re), f_mul_mesa(cx.im, -s.im)),
                f_add_mesa(f_mul_mesa(cx.im, s.re), f_mul_mesa(cx.re, -s.im)),
            );
            let new_cy = Cplx::new(
                f_sub_mesa(c_cy.re, conjs_cx.re),
                f_sub_mesa(c_cy.im, conjs_cx.im),
            );
            let s_cy = Cplx::new(
                f_sub_mesa(f_mul_mesa(s.re, cy.re), f_mul_mesa(cy.im, s.im)),
                f_add_mesa(f_mul_mesa(cy.re, s.im), f_mul_mesa(s.re, cy.im)),
            );
            let c_cx = Cplx::new(
                f_sub_mesa(f_mul_mesa(c, cx.re), f_mul_mesa(cx.im, 0.0)),
                f_add_mesa(f_mul_mesa(cx.re, 0.0), f_mul_mesa(c, cx.im)),
            );
            let new_cx = Cplx::new(
                f_add_mesa(s_cy.re, c_cx.re),
                f_add_mesa(s_cy.im, c_cx.im),
            );
            a[oy + i] = new_cy;
            a[ox + i] = new_cx;
        }
    } else {
        for i in 0..n {
            let cx = a[ox + i * incx];
            let cy = a[oy + i * incy];
            let c_cy = Cplx::new(
                f_sub_mesa(f_mul_mesa(c, cy.re), f_mul_mesa(0.0, cy.im)),
                f_add_mesa(f_mul_mesa(0.0, cy.re), f_mul_mesa(c, cy.im)),
            );
            let conjs_cx = Cplx::new(
                f_sub_mesa(f_mul_mesa(s.re, cx.re), f_mul_mesa(-s.im, cx.im)),
                f_add_mesa(f_mul_mesa(s.re, cx.im), f_mul_mesa(-s.im, cx.re)),
            );
            let new_cy = Cplx::new(
                f_sub_mesa(c_cy.re, conjs_cx.re),
                f_sub_mesa(c_cy.im, conjs_cx.im),
            );
            let s_cy = Cplx::new(
                f_sub_mesa(f_mul_mesa(s.re, cy.re), f_mul_mesa(cy.im, s.im)),
                f_add_mesa(f_mul_mesa(cy.re, s.im), f_mul_mesa(s.re, cy.im)),
            );
            let c_cx = Cplx::new(
                f_sub_mesa(f_mul_mesa(cx.re, c), f_mul_mesa(cx.im, 0.0)),
                f_add_mesa(f_mul_mesa(cx.im, c), f_mul_mesa(cx.re, 0.0)),
            );
            let new_cx = Cplx::new(
                f_add_mesa(s_cy.re, c_cx.re),
                f_add_mesa(s_cy.im, c_cx.im),
            );
            a[oy + i * incy] = new_cy;
            a[ox + i * incx] = new_cx;
        }
    }
}

/// `z.re^2 + z.im^2` with `z.re^2` as the `addsd` destination (`zlartg.o`
/// `+0x1c2`, `+0x229`, `+0x3b7`, `+0x3c3`, `+0x65a`, `+0x6c8`, `+0x7b4`).
#[inline]
fn zlartg_abssq(t: Cplx) -> f64 {
    f_add_mesa(f_mul_mesa(t.re, t.re), f_mul_mesa(t.im, t.im))
}

/// Complex-by-real division `z / d` as `zlartg.o` emits Smith's bottom
/// branch (`ratio = 0 / d` kept). Parameterized only by register-allocation
/// destination order at the call site:
/// - `t1_ratio_dst`: `ratio` is `dst` in `z.im * ratio`
/// - `t3_re_dst`: `z.re` is `dst` in `z.re * ratio`
/// - `div_d_dst`: `d` is `dst` in `d + 0 * ratio`
#[inline]
fn zlartg_div_real(
    z: Cplx,
    d: f64,
    t1_ratio_dst: bool,
    t3_re_dst: bool,
    div_d_dst: bool,
) -> Cplx {
    let ratio = f_div_mesa(0.0, d);
    let t2 = f_mul_mesa(0.0, ratio);
    let div = if div_d_dst {
        f_add_mesa(d, t2)
    } else {
        f_add_mesa(t2, d)
    };
    let t1 = if t1_ratio_dst {
        f_mul_mesa(ratio, z.im)
    } else {
        f_mul_mesa(z.im, ratio)
    };
    let t3 = if t3_re_dst {
        f_mul_mesa(z.re, ratio)
    } else {
        f_mul_mesa(ratio, z.re)
    };
    Cplx::new(
        f_div_mesa(f_add_mesa(t1, z.re), div),
        f_div_mesa(f_sub_mesa(z.im, t3), div),
    )
}

/// Complex-by-real division when `zlartg.o` folds `0 / d` to `0` (`+0x465`,
/// `+0x57a`, `+0x86a`).
#[inline]
fn zlartg_div_real_folded(
    z: Cplx,
    d: f64,
    div_d_dst: bool,
    t3_re_dst: bool,
) -> Cplx {
    let t1 = f_mul_mesa(z.im, 0.0);
    let tr = f_add_mesa(t1, z.re);
    let div = if div_d_dst {
        f_add_mesa(d, 0.0)
    } else {
        f_add_mesa(0.0, d)
    };
    let t3 = if t3_re_dst {
        f_mul_mesa(z.re, 0.0)
    } else {
        f_mul_mesa(0.0, z.re)
    };
    let ti = f_sub_mesa(z.im, t3);
    Cplx::new(f_div_mesa(tr, div), f_div_mesa(ti, div))
}

/// Selects which factor (`a` vs `b`) or term (`p_ir` vs `p_ri`) serves as
/// the SSE2 instruction destination operand in [`zlartg_cplx_mul`].
#[derive(Clone, Copy)]
enum MulDst {
    A,
    B,
}

#[derive(Clone, Copy)]
struct ZlartgMulOrder {
    re_ii: MulDst,
    im_ar: MulDst,
    im_br: MulDst,
    im_sum: MulDst,
}

/// Complex product `a * b` in `zlartg.o` matching call-site `mulsd`/`addsd`
/// destination operand order (`a = conj(g)` or `conj(gs)`, `b = q`).
#[inline]
fn zlartg_cplx_mul(a: Cplx, b: Cplx, order: ZlartgMulOrder) -> Cplx {
    let p_rr = f_mul_mesa(a.re, b.re);
    let p_ii = match order.re_ii {
        MulDst::B => f_mul_mesa(b.im, a.im),
        MulDst::A => f_mul_mesa(a.im, b.im),
    };
    let p_ir = match order.im_ar {
        MulDst::A => f_mul_mesa(a.re, b.im),
        MulDst::B => f_mul_mesa(b.im, a.re),
    };
    let p_ri = match order.im_br {
        MulDst::B => f_mul_mesa(b.re, a.im),
        MulDst::A => f_mul_mesa(a.im, b.re),
    };
    Cplx::new(
        f_sub_mesa(p_rr, p_ii),
        match order.im_sum {
            MulDst::A => f_add_mesa(p_ir, p_ri),
            MulDst::B => f_add_mesa(p_ri, p_ir),
        },
    )
}

/// `ZLARTG` (`SRC/zlartg.f90`, the 2021 Anderson algorithm): plane rotation
/// with `[c s; -conj(s) c] * [f; g] = [r; 0]`. `safmin = 2**(-1022)` and
/// `safmax = 2**1022` (`la_constants.f90:107-111`); every floating-point
/// operation matches the SDK `zlartg.o` operand order (#1976). Returns
/// `(c, s, r)`.
#[allow(
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::similar_names
)]
#[must_use]
pub fn zlartg(f: Cplx, g: Cplx) -> (f64, Cplx, Cplx) {
    const SAFMIN: f64 = f64::MIN_POSITIVE;
    const SAFMAX: f64 = 1.0 / SAFMIN;
    // zlartg.f90:143 (.LC4 = 2^-511, exact hardware sqrt of SAFMIN)
    let rtmin = f_sqrt_mesa(SAFMIN);
    if g.is_zero() {
        // zlartg.f90:147-150 (zlartg.o +0x19..+0x56)
        return (1.0, ZERO, f);
    }
    if f.is_zero() {
        // zlartg.f90:151-185
        if g.re == 0.0 {
            let r = g.im.abs();
            // zlartg.o +0x9e..+0xf4
            return (
                0.0,
                zlartg_div_real(g.conj(), r, false, false, false),
                Cplx::from_real(r),
            );
        } else if g.im == 0.0 {
            let r = g.re.abs();
            // zlartg.o +0x4b8..+0x526
            return (
                0.0,
                zlartg_div_real(g.conj(), r, false, false, false),
                Cplx::from_real(r),
            );
        }
        // max(abs(real(g)), abs(aimag(g))) (zlartg.f90:160): SDK zlartg.o
        // +0x67c computes `maxsd |g.re|,|g.im|`, so the imaginary part is
        // the destination operand (#1455).
        let g1 = fmax(g.im.abs(), g.re.abs());
        let rtmax = f_sqrt_mesa(f_div_mesa(SAFMAX, 2.0));
        if g1 > rtmin && g1 < rtmax {
            // zlartg.o +0x6a0..+0x710
            let g2 = zlartg_abssq(g);
            let d = f_sqrt_mesa(g2);
            return (
                0.0,
                zlartg_div_real(g.conj(), d, false, false, false),
                Cplx::from_real(d),
            );
        }
        // MIN(safmax, MAX(safmin, g1)) (zlartg.f90:176): zlartg.o
        // +0x740/+0x74c is `maxsd safmin,g1` then `minsd safmax` (#1455).
        let u = fmin(fmax(g1, SAFMIN), SAFMAX);
        // zlartg.o +0x768..+0x790 (`gs = g / u`), then +0x7bc..+0x7f1 (`s`)
        let gs = zlartg_div_real(g, u, false, true, false);
        let g2 = zlartg_abssq(gs);
        let d = f_sqrt_mesa(g2);
        return (
            0.0,
            zlartg_div_real(gs.conj(), d, false, false, false),
            Cplx::from_real(f_mul_mesa(d, u)),
        );
    }
    // zlartg.f90:187-189 (zlartg.o +0xf8..+0x135)
    let f1 = fmax(f.re.abs(), f.im.abs());
    let g1 = fmax(g.re.abs(), g.im.abs());
    let mut rtmax = f_sqrt_mesa(f_div_mesa(SAFMAX, 4.0));
    if f1 > rtmin && f1 < rtmax && g1 > rtmin && g1 < rtmax {
        // Unscaled algorithm (zlartg.f90:195-227, zlartg.o +0x38f..+0x4b2)
        let f2 = zlartg_abssq(f);
        let g2 = zlartg_abssq(g);
        // zlartg.o +0x3c7: `addsd f2, g2` -> g2 is destination
        let h2 = f_add_mesa(g2, f2);
        if f2 >= f_mul_mesa(h2, SAFMIN) {
            let c = f_sqrt_mesa(f_div_mesa(f2, h2));
            // zlartg.o +0x3ef..+0x433
            let r = zlartg_div_real(f, c, false, false, false);
            rtmax = f_mul_mesa(rtmax, 2.0);
            let s = if f2 > rtmin && h2 < rtmax {
                // zlartg.o +0x45d..+0x4b2 (`0 / d` folded to `0`, `d` as dst)
                let d = f_sqrt_mesa(f_mul_mesa(f2, h2));
                let q = zlartg_div_real_folded(f, d, true, false);
                zlartg_cplx_mul(
                    g.conj(),
                    q,
                    ZlartgMulOrder {
                        re_ii: MulDst::A,
                        im_ar: MulDst::B,
                        im_br: MulDst::B,
                        im_sum: MulDst::A,
                    },
                )
            } else {
                // zlartg.o +0x925..+0x97e (`div = h2 + t2`)
                let q = zlartg_div_real(r, h2, false, true, true);
                zlartg_cplx_mul(
                    g.conj(),
                    q,
                    ZlartgMulOrder {
                        re_ii: MulDst::A,
                        im_ar: MulDst::B,
                        im_br: MulDst::B,
                        im_sum: MulDst::A,
                    },
                )
            };
            (c, s, r)
        } else {
            // zlartg.o +0x866..+0x924, +0x97f..+0x999
            let d = f_sqrt_mesa(f_mul_mesa(f2, h2));
            let c = f_div_mesa(f2, d);
            let r = if c >= SAFMIN {
                zlartg_div_real_folded(f, c, false, true)
            } else {
                let q2 = f_div_mesa(h2, d);
                Cplx::new(
                    f_sub_mesa(f_mul_mesa(q2, f.re), f_mul_mesa(f.im, 0.0)),
                    f_add_mesa(f_mul_mesa(q2, f.im), f_mul_mesa(f.re, 0.0)),
                )
            };
            let q = zlartg_div_real(f, d, false, false, false);
            // zlartg.o +0x8ff..+0x917
            let s = zlartg_cplx_mul(
                g.conj(),
                q,
                ZlartgMulOrder {
                    re_ii: MulDst::A,
                    im_ar: MulDst::B,
                    im_br: MulDst::A,
                    im_sum: MulDst::A,
                },
            );
            (c, s, r)
        }
    } else {
        // Scaled algorithm (zlartg.f90:232-286)
        // MIN(safmax, MAX(safmin, f1, g1)) (zlartg.f90:232): SDK zlartg.o
        // +0x15b/+0x160/+0x165 (and +0x530/+0x54b when f1 > rtmin).
        let u = fmin(fmax(g1, fmax(f1, SAFMIN)), SAFMAX);
        // zlartg.o +0x17b..+0x1ab
        let g_ratio = f_div_mesa(0.0, u);
        let g_div = f_add_mesa(f_mul_mesa(0.0, g_ratio), u);
        let gs = zlartg_div_real(g, u, false, true, false);
        let g2 = zlartg_abssq(gs);
        let (w, fs, f2, h2);
        if f_div_mesa(f1, u) < rtmin {
            // zlartg.o +0x1cd..+0x232
            let v = fmin(fmax(f1, SAFMIN), SAFMAX);
            w = f_div_mesa(v, u);
            fs = zlartg_div_real(f, v, true, false, false);
            f2 = zlartg_abssq(fs);
            let w2 = f_mul_mesa(w, w);
            h2 = f_add_mesa(f_mul_mesa(w2, f2), g2);
        } else {
            // zlartg.o +0x620..+0x667 reuses `g_ratio = 0 / u` and `g_div`!
            w = 1.0;
            let tr = f_add_mesa(f_mul_mesa(g_ratio, f.im), f.re);
            let ti = f_sub_mesa(f.im, f_mul_mesa(g_ratio, f.re));
            fs = Cplx::new(f_div_mesa(tr, g_div), f_div_mesa(ti, g_div));
            f2 = zlartg_abssq(fs);
            h2 = f_add_mesa(g2, f2);
        }
        let (c, s, r);
        if f2 >= f_mul_mesa(h2, SAFMIN) {
            // zlartg.o +0x253..+0x31c, +0x800..+0x861
            c = f_sqrt_mesa(f_div_mesa(f2, h2));
            r = zlartg_div_real(fs, c, false, false, false);
            rtmax = f_mul_mesa(rtmax, 2.0);
            s = if f2 > rtmin && h2 < rtmax {
                let d = f_sqrt_mesa(f_mul_mesa(f2, h2));
                let q = zlartg_div_real(fs, d, false, false, false);
                zlartg_cplx_mul(
                    gs.conj(),
                    q,
                    ZlartgMulOrder {
                        re_ii: MulDst::A,
                        im_ar: MulDst::B,
                        im_br: MulDst::B,
                        im_sum: MulDst::B,
                    },
                )
            } else {
                let q = zlartg_div_real(r, h2, false, false, false);
                zlartg_cplx_mul(
                    gs.conj(),
                    q,
                    ZlartgMulOrder {
                        re_ii: MulDst::B,
                        im_ar: MulDst::A,
                        im_br: MulDst::B,
                        im_sum: MulDst::A,
                    },
                )
            };
        } else {
            // zlartg.o +0x558..+0x614, +0x718..+0x735
            let d = f_sqrt_mesa(f_mul_mesa(f2, h2));
            c = f_div_mesa(f2, d);
            r = if c >= SAFMIN {
                zlartg_div_real_folded(fs, c, false, true)
            } else {
                let q2 = f_div_mesa(h2, d);
                // zlartg.o +0x72b/+0x730: r.im addsd has `fs.re * 0` as dst
                Cplx::new(
                    f_sub_mesa(f_mul_mesa(q2, fs.re), f_mul_mesa(fs.im, 0.0)),
                    f_add_mesa(f_mul_mesa(fs.re, 0.0), f_mul_mesa(q2, fs.im)),
                )
            };
            let q = zlartg_div_real(fs, d, false, true, false);
            s = zlartg_cplx_mul(
                gs.conj(),
                q,
                ZlartgMulOrder {
                    re_ii: MulDst::B,
                    im_ar: MulDst::A,
                    im_br: MulDst::B,
                    im_sum: MulDst::B,
                },
            );
        }
        // zlartg.o +0x320..+0x362: `(w * c, s, r.re * u - r.im * 0, r.im * u + 0 * r.re)`
        (
            f_mul_mesa(w, c),
            s,
            Cplx::new(
                f_sub_mesa(f_mul_mesa(r.re, u), f_mul_mesa(r.im, 0.0)),
                f_add_mesa(f_mul_mesa(r.im, u), f_mul_mesa(0.0, r.re)),
            ),
        )
    }
}

/// `ZTREXC` (`SRC/ztrexc.f`): reorder the Schur form `T` so that the
/// diagonal element at `ifst` moves to `ilst`, updating `Q` when
/// `compq = 'V'`.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream's argument checks.
fn ztrexc(
    compq: u8,
    n: usize,
    t: &mut [Cplx],
    ldt: usize,
    q: &mut [Cplx],
    ldq: usize,
    ifst: usize,
    ilst: usize,
) -> Result<(), LapackError> {
    // ztrexc.f:161-179
    let wantq = lsame(compq, b'V');
    if !lsame(compq, b'N') && !wantq {
        return Err(bad("ZTREXC", -1));
    } else if ldt < n.max(1) {
        return Err(bad("ZTREXC", -4));
    } else if ldq < 1 || (wantq && ldq < n.max(1)) {
        return Err(bad("ZTREXC", -6));
    } else if (ifst < 1 || ifst > n) && n > 0 {
        return Err(bad("ZTREXC", -7));
    } else if (ilst < 1 || ilst > n) && n > 0 {
        return Err(bad("ZTREXC", -8));
    }
    // ztrexc.f:183-200
    if n <= 1 || ifst == ilst {
        return Ok(());
    }
    let ks: Vec<usize> = if ifst < ilst {
        (ifst..ilst).collect()
    } else {
        (ilst..ifst).rev().collect()
    };
    // ztrexc.f:202-232
    for k in ks {
        let t11 = t[ix(k, k, ldt)];
        let t22 = t[ix(k + 1, k + 1, ldt)];
        let (cs, sn, _) = zlartg(t[ix(k, k + 1, ldt)], t22 - t11);
        if k + 2 <= n {
            zrot_in(
                n - k - 1,
                t,
                ix(k, k + 2, ldt),
                ldt,
                ix(k + 1, k + 2, ldt),
                ldt,
                cs,
                sn,
            );
        }
        zrot_in(
            k - 1,
            t,
            ix(1, k, ldt),
            1,
            ix(1, k + 1, ldt),
            1,
            cs,
            sn.conj(),
        );
        t[ix(k, k, ldt)] = t22;
        t[ix(k + 1, k + 1, ldt)] = t11;
        if wantq {
            zrot_in(
                n,
                q,
                ix(1, k, ldq),
                1,
                ix(1, k + 1, ldq),
                1,
                cs,
                sn.conj(),
            );
        }
    }
    Ok(())
}

/// `ZLAHR2` (`SRC/zlahr2.f`): reduce the first `nb` columns of the
/// trailing `(n-k+1) x (n-k+1)` part of `A` (`a` starts at the block's
/// first column) so that elements below the `k`-th subdiagonal are zero,
/// returning the block reflector's `T` and `Y = A*V*T`.
///
/// # Errors
///
/// Propagates BLAS argument errors.
fn zlahr2(
    n: usize,
    k: usize,
    nb: usize,
    a: &mut [Cplx],
    lda: usize,
    tau: &mut [Cplx],
    t: &mut [Cplx],
    ldt: usize,
    y: &mut [Cplx],
    ldy: usize,
) -> Result<(), LapackError> {
    // zlahr2.f:216-217
    if n <= 1 {
        return Ok(());
    }
    let tnb = ix(1, nb, ldt);
    let mut ei = ZERO;
    for i in 1..=nb {
        if i > 1 {
            // Update A(K+1:N,I): b := b - Y*V(I-1,:)**H (zlahr2.f:226-229)
            zlacgv(i - 1, &mut a[ix(k + i - 1, 1, lda)..], lda);
            let row: Vec<Cplx> =
                (1..i).map(|c| a[ix(k + i - 1, c, lda)]).collect();
            zgemv(
                b'N',
                n - k,
                i - 1,
                -ONE,
                &y[ix(k + 1, 1, ldy)..],
                ldy,
                &row,
                1,
                ONE,
                &mut a[ix(k + 1, i, lda)..],
                1,
            )?;
            zlacgv(i - 1, &mut a[ix(k + i - 1, 1, lda)..], lda);
            // Apply I - V*T**H*V**H from the left, T(:,NB) as workspace
            // (zlahr2.f:241-269)
            zcopy(i - 1, &a[ix(k + 1, i, lda)..], 1, &mut t[tnb..], 1);
            ztrmv(
                b'L',
                b'C',
                b'U',
                i - 1,
                &a[ix(k + 1, 1, lda)..],
                lda,
                &mut t[tnb..],
            )?;
            zgemv(
                b'C',
                n - k - i + 1,
                i - 1,
                ONE,
                &a[ix(k + i, 1, lda)..],
                lda,
                &a[ix(k + i, i, lda)..],
                1,
                ONE,
                &mut t[tnb..],
                1,
            )?;
            let mut wv = t[tnb..tnb + i - 1].to_vec();
            ztrmv(b'U', b'C', b'N', i - 1, t, ldt, &mut wv)?;
            t[tnb..tnb + i - 1].copy_from_slice(&wv);
            {
                let (lo, hi) = a.split_at_mut(ix(1, i, lda));
                zgemv(
                    b'N',
                    n - k - i + 1,
                    i - 1,
                    -ONE,
                    &lo[ix(k + i, 1, lda)..],
                    lda,
                    &t[tnb..],
                    1,
                    ONE,
                    &mut hi[k + i - 1..],
                    1,
                )?;
            }
            ztrmv(
                b'L',
                b'N',
                b'U',
                i - 1,
                &a[ix(k + 1, 1, lda)..],
                lda,
                &mut t[tnb..],
            )?;
            zaxpy(i - 1, -ONE, &t[tnb..], 1, &mut a[ix(k + 1, i, lda)..], 1);
            a[ix(k + i - 1, i - 1, lda)] = ei;
        }
        // Elementary reflector H(I) (zlahr2.f:277-280)
        let mut alpha = a[ix(k + i, i, lda)];
        let xs = ix((k + i + 1).min(n), i, lda);
        tau[i - 1] = zlarfg(n - k - i + 1, &mut alpha, &mut a[xs..], 1);
        a[ix(k + i, i, lda)] = alpha;
        ei = a[ix(k + i, i, lda)];
        a[ix(k + i, i, lda)] = ONE;
        // Y(K+1:N,I) (zlahr2.f:284-293)
        zgemv(
            b'N',
            n - k,
            n - k - i + 1,
            ONE,
            &a[ix(k + 1, i + 1, lda)..],
            lda,
            &a[ix(k + i, i, lda)..],
            1,
            ZERO,
            &mut y[ix(k + 1, i, ldy)..],
            1,
        )?;
        zgemv(
            b'C',
            n - k - i + 1,
            i - 1,
            ONE,
            &a[ix(k + i, 1, lda)..],
            lda,
            &a[ix(k + i, i, lda)..],
            1,
            ZERO,
            &mut t[ix(1, i, ldt)..],
            1,
        )?;
        if i > 1 {
            let (ylo, yhi) = y.split_at_mut(ix(1, i, ldy));
            zgemv(
                b'N',
                n - k,
                i - 1,
                -ONE,
                &ylo[ix(k + 1, 1, ldy)..],
                ldy,
                &t[ix(1, i, ldt)..],
                1,
                ONE,
                &mut yhi[k..],
                1,
            )?;
        }
        zscal(n - k, tau[i - 1], &mut y[ix(k + 1, i, ldy)..], 1);
        // T(1:I,I) (zlahr2.f:297-301)
        zscal(i - 1, -tau[i - 1], &mut t[ix(1, i, ldt)..], 1);
        if i > 1 {
            let (tlo, thi) = t.split_at_mut(ix(1, i, ldt));
            ztrmv(b'U', b'N', b'N', i - 1, tlo, ldt, thi)?;
        }
        t[ix(i, i, ldt)] = tau[i - 1];
    }
    a[ix(k + nb, nb, lda)] = ei;
    // Y(1:K,1:NB) (zlahr2.f:308-319)
    zlacpy(b'A', k, nb, &a[ix(1, 2, lda)..], lda, y, ldy);
    ztrmm_right(
        b'L',
        b'N',
        b'U',
        k,
        nb,
        ONE,
        &a[ix(k + 1, 1, lda)..],
        lda,
        y,
        ldy,
    )?;
    if n > k + nb {
        zgemm(
            b'N',
            b'N',
            k,
            nb,
            n - k - nb,
            ONE,
            &a[ix(1, 2 + nb, lda)..],
            lda,
            &a[ix(k + 1 + nb, 1, lda)..],
            lda,
            ONE,
            y,
            ldy,
        )?;
    }
    ztrmm_right(b'U', b'N', b'N', k, nb, ONE, t, ldt, y, ldy)
}

/// `ZUNMHR` (`SRC/zunmhr.f`): apply the unitary `Q` from `ZGEHRD` to `C`
/// through [`zunmqr`]. Returns `WORK(1)` (`LWKOPT = NW*32`).
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream's argument checks.
#[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
fn zunmhr(
    side: u8,
    trans: u8,
    m: usize,
    n: usize,
    ilo: usize,
    ihi: usize,
    a: &mut [Cplx],
    lda: usize,
    tau: &[Cplx],
    c: &mut [Cplx],
    ldc: usize,
    lwork: isize,
) -> Result<usize, LapackError> {
    // zunmhr.f:212-262
    let left = lsame(side, b'L');
    let lquery = lwork == -1;
    let (nq, nw) = if left { (m, n.max(1)) } else { (n, m.max(1)) };
    if !left && !lsame(side, b'R') {
        return Err(bad("ZUNMHR", -1));
    } else if !lsame(trans, b'N') && !lsame(trans, b'C') {
        return Err(bad("ZUNMHR", -2));
    } else if ilo < 1 || ilo > nq.max(1) {
        return Err(bad("ZUNMHR", -5));
    } else if ihi < ilo.min(nq) || ihi > nq {
        return Err(bad("ZUNMHR", -6));
    } else if lda < nq.max(1) {
        return Err(bad("ZUNMHR", -8));
    } else if ldc < m.max(1) {
        return Err(bad("ZUNMHR", -11));
    } else if lwork < nw as isize && !lquery {
        return Err(bad("ZUNMHR", -13));
    }
    // NB = ILAENV(1, 'ZUNMQR', SIDE//TRANS) = 32 (zunmhr.f:247-254)
    let lwkopt = nw * NB32;
    if lquery {
        return Ok(lwkopt);
    }
    // zunmhr.f:266-286 (NH = IHI - ILO >= 0 once NQ > 0)
    if m == 0 || n == 0 {
        return Ok(1);
    }
    let nh = ihi - ilo;
    if nh == 0 {
        return Ok(1);
    }
    let (mi, ni, i1, i2) = if left {
        (nh, n, ilo + 1, 1)
    } else {
        (m, nh, 1, ilo + 1)
    };
    zunmqr(
        side,
        trans,
        mi,
        ni,
        nh,
        &mut a[ix(ilo + 1, ilo, lda)..],
        lda,
        &tau[ilo - 1..],
        &mut c[ix(i1, i2, ldc)..],
        ldc,
        lwork as usize,
    )?;
    Ok(lwkopt)
}

/// `IPARMQ` shift count `NS` (`SRC/iparmq.f:264-278`) for an active block
/// of order `nh`.
///
/// For `150 <= nh < 590` upstream divides by
/// `NINT(LOG(REAL(NH))/LOG(TWO))`, evaluated in single precision (the SDK
/// object calls CRMATH `log_r_sp` and `lroundf`). That is the integer `k`
/// with `2**(2k-1) <= nh**2 < 2**(2k+1)`: `log2(nh)` is never within
/// `1e-4` of a half integer for these `nh` (the nearest cases are 181 and
/// 362, at about `1.6e-4`), far beyond the single-precision rounding of
/// the quotient, so the integer form below gives the same `k` (7 up to
/// 181, 8 up to 362, then 9).
fn iparmq_ns(nh: usize) -> usize {
    let mut ns = 2;
    if nh >= 30 {
        ns = 4;
    }
    if nh >= 60 {
        ns = 10;
    }
    if nh >= 150 {
        let sq = (nh as u128) * (nh as u128);
        let mut k = 0_usize;
        while sq >= 1_u128 << (2 * k + 1) {
            k += 1;
        }
        ns = 10.max(nh / k);
    }
    if nh >= 590 {
        ns = 64;
    }
    if nh >= 3000 {
        ns = 128;
    }
    if nh >= 6000 {
        ns = 256;
    }
    2.max(ns - ns % 2)
}

/// `IPARMQ(13)`, the deflation window size (`iparmq.f:304-312`,
/// `KNWSWP = 500`).
fn iparmq_nw(nh: usize) -> usize {
    let ns = iparmq_ns(nh);
    if nh <= 500 {
        ns
    } else {
        3 * ns / 2
    }
}

/// `IPARMQ(16)` for `ZLAQR0`/`ZLAQR4` (`iparmq.f:326-390`): `2` when the
/// shift count reaches `KACMIN = K22MIN = 14`, else `0`.
fn iparmq_kacc22(nh: usize) -> usize {
    let ns = iparmq_ns(nh);
    let mut k = 0;
    if ns >= 14 {
        k = 1;
    }
    if ns >= 14 {
        k = 2;
    }
    k
}

/// `ZLAQR1` (`SRC/zlaqr1.f`): a multiple of the first column of
/// `(H - s1*I)*(H - s2*I)` for `n = 2` or `3`, scaled to avoid overflow.
pub fn zlaqr1(
    n: usize,
    h: &[Cplx],
    ldh: usize,
    s1: Cplx,
    s2: Cplx,
    v: &mut [Cplx],
) {
    // zlaqr1.f:145-147
    if n != 2 && n != 3 {
        return;
    }
    // zlaqr1.o +0x3b..+0x8e
    let h11 = h[ix(1, 1, ldh)];
    let h21 = h[ix(2, 1, ldh)];
    let d11_s2 =
        Cplx::new(f_sub_mesa(h11.re, s2.re), f_sub_mesa(h11.im, s2.im));
    let s21 = f_add_mesa(h21.im.abs(), h21.re.abs());
    let s11 = f_add_mesa(d11_s2.im.abs(), d11_s2.re.abs());
    let s_2 = f_add_mesa(s21, s11);
    if n == 2 {
        // zlaqr1.f:150-159 (zlaqr1.o +0x390..+0x4e7)
        if s_2 == 0.0 {
            v[0] = ZERO;
            v[1] = ZERO;
        } else {
            let ratio = f_div_mesa(0.0, s_2);
            let div = f_add_mesa(f_mul_mesa(0.0, ratio), s_2);
            let h21s = Cplx::new(
                f_div_mesa(f_add_mesa(f_mul_mesa(ratio, h21.im), h21.re), div),
                f_div_mesa(f_sub_mesa(h21.im, f_mul_mesa(h21.re, ratio)), div),
            );
            let d11_s2_s = Cplx::new(
                f_div_mesa(
                    f_add_mesa(f_mul_mesa(ratio, d11_s2.im), d11_s2.re),
                    div,
                ),
                f_div_mesa(
                    f_sub_mesa(d11_s2.im, f_mul_mesa(ratio, d11_s2.re)),
                    div,
                ),
            );
            let d11_s1 =
                Cplx::new(f_sub_mesa(h11.re, s1.re), f_sub_mesa(h11.im, s1.im));
            let h12 = h[ix(1, 2, ldh)];
            let h22 = h[ix(2, 2, ldh)];
            let p1 = Cplx::new(
                f_sub_mesa(
                    f_mul_mesa(h21s.re, h12.re),
                    f_mul_mesa(h12.im, h21s.im),
                ),
                f_add_mesa(
                    f_mul_mesa(h12.re, h21s.im),
                    f_mul_mesa(h12.im, h21s.re),
                ),
            );
            let p2 = Cplx::new(
                f_sub_mesa(
                    f_mul_mesa(d11_s1.re, d11_s2_s.re),
                    f_mul_mesa(d11_s1.im, d11_s2_s.im),
                ),
                f_add_mesa(
                    f_mul_mesa(d11_s1.re, d11_s2_s.im),
                    f_mul_mesa(d11_s1.im, d11_s2_s.re),
                ),
            );
            v[0] =
                Cplx::new(f_add_mesa(p1.re, p2.re), f_add_mesa(p1.im, p2.im));
            let t = Cplx::new(
                f_sub_mesa(
                    f_sub_mesa(f_add_mesa(h22.re, h11.re), s1.re),
                    s2.re,
                ),
                f_sub_mesa(
                    f_sub_mesa(f_add_mesa(h22.im, h11.im), s1.im),
                    s2.im,
                ),
            );
            v[1] = Cplx::new(
                f_sub_mesa(
                    f_mul_mesa(h21s.re, t.re),
                    f_mul_mesa(h21s.im, t.im),
                ),
                f_add_mesa(
                    f_mul_mesa(h21s.im, t.re),
                    f_mul_mesa(h21s.re, t.im),
                ),
            );
        }
    } else {
        // zlaqr1.f:161-174 (zlaqr1.o +0x9b..+0x389)
        let h31 = h[ix(3, 1, ldh)];
        let s31 = f_add_mesa(h31.re.abs(), h31.im.abs());
        let s = f_add_mesa(s31, s_2);
        if s == 0.0 {
            v[0] = ZERO;
            v[1] = ZERO;
            v[2] = ZERO;
        } else {
            let ratio = f_div_mesa(0.0, s);
            let div = f_add_mesa(f_mul_mesa(0.0, ratio), s);
            let h31s = Cplx::new(
                f_div_mesa(f_add_mesa(f_mul_mesa(h31.im, ratio), h31.re), div),
                f_div_mesa(f_sub_mesa(h31.im, f_mul_mesa(h31.re, ratio)), div),
            );
            let h21s = Cplx::new(
                f_div_mesa(f_add_mesa(f_mul_mesa(ratio, h21.im), h21.re), div),
                f_div_mesa(f_sub_mesa(h21.im, f_mul_mesa(h21.re, ratio)), div),
            );
            let d11_s2_s = Cplx::new(
                f_div_mesa(
                    f_add_mesa(f_mul_mesa(d11_s2.im, ratio), d11_s2.re),
                    div,
                ),
                f_div_mesa(
                    f_sub_mesa(d11_s2.im, f_mul_mesa(ratio, d11_s2.re)),
                    div,
                ),
            );
            let d11_s1 =
                Cplx::new(f_sub_mesa(h11.re, s1.re), f_sub_mesa(h11.im, s1.im));
            let h12 = h[ix(1, 2, ldh)];
            let h22 = h[ix(2, 2, ldh)];
            let h32 = h[ix(3, 2, ldh)];
            let h13 = h[ix(1, 3, ldh)];
            let h23 = h[ix(2, 3, ldh)];
            let h33 = h[ix(3, 3, ldh)];
            let p0 = Cplx::new(
                f_sub_mesa(
                    f_mul_mesa(d11_s1.re, d11_s2_s.re),
                    f_mul_mesa(d11_s1.im, d11_s2_s.im),
                ),
                f_add_mesa(
                    f_mul_mesa(d11_s1.im, d11_s2_s.re),
                    f_mul_mesa(d11_s2_s.im, d11_s1.re),
                ),
            );
            let p1 = Cplx::new(
                f_sub_mesa(
                    f_mul_mesa(h12.re, h21s.re),
                    f_mul_mesa(h12.im, h21s.im),
                ),
                f_add_mesa(
                    f_mul_mesa(h12.re, h21s.im),
                    f_mul_mesa(h12.im, h21s.re),
                ),
            );
            let p2 = Cplx::new(
                f_sub_mesa(
                    f_mul_mesa(h13.re, h31s.re),
                    f_mul_mesa(h13.im, h31s.im),
                ),
                f_add_mesa(
                    f_mul_mesa(h13.re, h31s.im),
                    f_mul_mesa(h13.im, h31s.re),
                ),
            );
            v[0] = Cplx::new(
                f_add_mesa(f_add_mesa(p1.re, p0.re), p2.re),
                f_add_mesa(f_add_mesa(p0.im, p1.im), p2.im),
            );
            let t2 = Cplx::new(
                f_sub_mesa(
                    f_sub_mesa(f_add_mesa(h22.re, h11.re), s1.re),
                    s2.re,
                ),
                f_sub_mesa(
                    f_sub_mesa(f_add_mesa(h22.im, h11.im), s1.im),
                    s2.im,
                ),
            );
            let q1 = Cplx::new(
                f_sub_mesa(
                    f_mul_mesa(h21s.re, t2.re),
                    f_mul_mesa(h21s.im, t2.im),
                ),
                f_add_mesa(
                    f_mul_mesa(t2.re, h21s.im),
                    f_mul_mesa(t2.im, h21s.re),
                ),
            );
            let q2 = Cplx::new(
                f_sub_mesa(
                    f_mul_mesa(h31s.re, h23.re),
                    f_mul_mesa(h31s.im, h23.im),
                ),
                f_add_mesa(
                    f_mul_mesa(h23.re, h31s.im),
                    f_mul_mesa(h23.im, h31s.re),
                ),
            );
            v[1] =
                Cplx::new(f_add_mesa(q1.re, q2.re), f_add_mesa(q1.im, q2.im));
            let t3 = Cplx::new(
                f_sub_mesa(
                    f_sub_mesa(f_add_mesa(h33.re, h11.re), s1.re),
                    s2.re,
                ),
                f_sub_mesa(
                    f_sub_mesa(f_add_mesa(h33.im, h11.im), s1.im),
                    s2.im,
                ),
            );
            let r1 = Cplx::new(
                f_sub_mesa(
                    f_mul_mesa(h31s.re, t3.re),
                    f_mul_mesa(h31s.im, t3.im),
                ),
                f_add_mesa(
                    f_mul_mesa(h31s.im, t3.re),
                    f_mul_mesa(h31s.re, t3.im),
                ),
            );
            let r2 = Cplx::new(
                f_sub_mesa(
                    f_mul_mesa(h21s.re, h32.re),
                    f_mul_mesa(h21s.im, h32.im),
                ),
                f_add_mesa(
                    f_mul_mesa(h21s.im, h32.re),
                    f_mul_mesa(h21s.re, h32.im),
                ),
            );
            v[2] =
                Cplx::new(f_add_mesa(r1.re, r2.re), f_add_mesa(r1.im, r2.im));
        }
    }
}

/// Vigilant deflation check of `ZLAQR5` (`zlaqr5.f:461-494`, repeated at
/// `zlaqr5.f:650-682`): set `H(K+1,K) = 0` when it is negligible by both the
/// classical and the Ahues & Tisseur criteria. Requires `H(K+1,K) != 0`.
fn laqr5_vigilant(
    h: &mut [Cplx],
    ldh: usize,
    k: isize,
    ktop: isize,
    kbot: isize,
    smlnum: f64,
    ulp: f64,
) {
    let hh = |h: &[Cplx], r: isize, c: isize| h[p(r, c, ldh)];
    let mut tst1 = dcabs1(hh(h, k, k)) + dcabs1(hh(h, k + 1, k + 1));
    if tst1 == 0.0 {
        if k > ktop {
            tst1 += dcabs1(hh(h, k, k - 1));
        }
        if k >= ktop + 2 {
            tst1 += dcabs1(hh(h, k, k - 2));
        }
        if k >= ktop + 3 {
            tst1 += dcabs1(hh(h, k, k - 3));
        }
        if k <= kbot - 2 {
            tst1 += dcabs1(hh(h, k + 2, k + 1));
        }
        if k <= kbot - 3 {
            tst1 += dcabs1(hh(h, k + 3, k + 1));
        }
        if k <= kbot - 4 {
            tst1 += dcabs1(hh(h, k + 4, k + 1));
        }
    }
    if dcabs1(hh(h, k + 1, k)) <= fmax(smlnum, ulp * tst1) {
        let h12 = fmax(dcabs1(hh(h, k + 1, k)), dcabs1(hh(h, k, k + 1)));
        let h21 = fmin(dcabs1(hh(h, k + 1, k)), dcabs1(hh(h, k, k + 1)));
        let h11 = fmax(
            dcabs1(hh(h, k + 1, k + 1)),
            dcabs1(hh(h, k, k) - hh(h, k + 1, k + 1)),
        );
        let h22 = fmin(
            dcabs1(hh(h, k + 1, k + 1)),
            dcabs1(hh(h, k, k) - hh(h, k + 1, k + 1)),
        );
        let scl = h11 + h12;
        let tst2 = h22 * (h11 / scl);
        if tst2 == 0.0 || h21 * (h12 / scl) <= fmax(smlnum, ulp * tst2) {
            h[p(k + 1, k, ldh)] = ZERO;
        }
    }
}

/// `ZLAQR5` (`SRC/zlaqr5.f`): one small-bulge multishift QR sweep with
/// `nshfts` shifts `s` on the active block `ktop..kbot`. `v` (`3 x NS/2`),
/// `u` (`KDU x KDU`), `wv` (`nv` rows) and `wh` (`nh` columns) are
/// workspace; `kacc22 > 0` accumulates the reflections in `U` and applies
/// them with `ZGEMM`.
///
/// # Errors
///
/// Propagates BLAS argument errors.
#[allow(
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn zlaqr5(
    wantt: bool,
    wantz: bool,
    kacc22: usize,
    n: usize,
    ktop: usize,
    kbot: usize,
    nshfts: usize,
    s: &[Cplx],
    h: &mut [Cplx],
    ldh: usize,
    iloz: usize,
    ihiz: usize,
    z: &mut [Cplx],
    ldz: usize,
    v: &mut [Cplx],
    ldv: usize,
    u: &mut [Cplx],
    ldu: usize,
    nv: usize,
    wv: &mut [Cplx],
    ldwv: usize,
    nh: usize,
    wh: &mut [Cplx],
    ldwh: usize,
) -> Result<(), LapackError> {
    // zlaqr5.f:315-327
    if nshfts < 2 || ktop >= kbot {
        return Ok(());
    }
    let ns = nshfts - nshfts % 2;
    // zlaqr5.f:331-339
    let safmin = dlamch::SFMIN;
    let ulp = dlamch::PREC;
    let smlnum = safmin * ((n as f64) / ulp);
    let accum = kacc22 == 1 || kacc22 == 2;
    // zlaqr5.f:343-352
    if ktop + 2 <= kbot {
        h[ix(ktop + 2, ktop, ldh)] = ZERO;
    }
    let nbmps = (ns / 2) as isize;
    let kdu = 4 * nbmps;
    let (ktop_i, kbot_i, n_i) = (ktop as isize, kbot as isize, n as isize);
    let s_at = |i: isize| s[(i - 1) as usize];

    // Chains of NBMPS bulges (zlaqr5.f:356-809)
    let mut incol = ktop_i - 2 * nbmps + 1;
    while incol <= kbot_i - 2 {
        let jtop = if accum {
            ktop_i.max(incol)
        } else if wantt {
            1
        } else {
            ktop_i
        };
        let ndcol = incol + kdu;
        if accum {
            zlaset(b'A', kdu as usize, kdu as usize, ZERO, ONE, u, ldu);
        }
        // Near-the-diagonal bulge chase (zlaqr5.f:384-757)
        for krcol in incol..=(incol + 2 * nbmps - 1).min(kbot_i - 2) {
            let mtop = 1.max((ktop_i - krcol) / 2 + 1);
            let mbot = nbmps.min((kbot_i - krcol - 1) / 2);
            let m22 = mbot + 1;
            let bmp22 = mbot < nbmps && krcol + 2 * (m22 - 1) == kbot_i - 2;
            if bmp22 {
                // 2-by-2 reflection at the bottom (zlaqr5.f:407-419)
                let k = krcol + 2 * (m22 - 1);
                if k == ktop_i - 1 {
                    zlaqr1(
                        2,
                        &h[p(k + 1, k + 1, ldh)..],
                        ldh,
                        s_at(2 * m22 - 1),
                        s_at(2 * m22),
                        &mut v[p(1, m22, ldv)..],
                    );
                    let mut beta = v[p(1, m22, ldv)];
                    let tau = zlarfg(2, &mut beta, &mut v[p(2, m22, ldv)..], 1);
                    v[p(1, m22, ldv)] = tau;
                } else {
                    let mut beta = h[p(k + 1, k, ldh)];
                    v[p(2, m22, ldv)] = h[p(k + 2, k, ldh)];
                    let tau = zlarfg(2, &mut beta, &mut v[p(2, m22, ldv)..], 1);
                    v[p(1, m22, ldv)] = tau;
                    h[p(k + 1, k, ldh)] = beta;
                    h[p(k + 2, k, ldh)] = ZERO;
                }
                // Update from the right (zlaqr5.f:425-431)
                let v1 = v[p(1, m22, ldv)];
                let v2 = v[p(2, m22, ldv)];
                let t1 = v1;
                let t2 = t1 * v2.conj();
                for j in jtop..=kbot_i.min(k + 3) {
                    let refsum = h[p(j, k + 1, ldh)] + v2 * h[p(j, k + 2, ldh)];
                    h[p(j, k + 1, ldh)] = h[p(j, k + 1, ldh)] - refsum * t1;
                    h[p(j, k + 2, ldh)] = h[p(j, k + 2, ldh)] - refsum * t2;
                }
                // Update from the left (zlaqr5.f:436-450)
                let jbot = if accum {
                    ndcol.min(kbot_i)
                } else if wantt {
                    n_i
                } else {
                    kbot_i
                };
                let t1 = v1.conj();
                let t2 = t1 * v2;
                for j in k + 1..=jbot {
                    let refsum =
                        h[p(k + 1, j, ldh)] + v2.conj() * h[p(k + 2, j, ldh)];
                    h[p(k + 1, j, ldh)] = h[p(k + 1, j, ldh)] - refsum * t1;
                    h[p(k + 2, j, ldh)] = h[p(k + 2, j, ldh)] - refsum * t2;
                }
                // zlaqr5.f:461-495
                if k >= ktop_i && !h[p(k + 1, k, ldh)].is_zero() {
                    laqr5_vigilant(h, ldh, k, ktop_i, kbot_i, smlnum, ulp);
                }
                // Accumulate the transformation (zlaqr5.f:499-516)
                if accum {
                    let kms = k - incol;
                    for j in 1.max(ktop_i - incol)..=kdu {
                        let refsum = v1
                            * (u[p(j, kms + 1, ldu)]
                                + v2 * u[p(j, kms + 2, ldu)]);
                        u[p(j, kms + 1, ldu)] = u[p(j, kms + 1, ldu)] - refsum;
                        u[p(j, kms + 2, ldu)] =
                            u[p(j, kms + 2, ldu)] - refsum * v2.conj();
                    }
                } else if wantz {
                    for j in iloz as isize..=ihiz as isize {
                        let refsum = v1
                            * (z[p(j, k + 1, ldz)] + v2 * z[p(j, k + 2, ldz)]);
                        z[p(j, k + 1, ldz)] = z[p(j, k + 1, ldz)] - refsum;
                        z[p(j, k + 2, ldz)] =
                            z[p(j, k + 2, ldz)] - refsum * v2.conj();
                    }
                }
            }

            // Chain of 3-by-3 reflections (zlaqr5.f:521-683)
            for m in (mtop..=mbot).rev() {
                let k = krcol + 2 * (m - 1);
                if k == ktop_i - 1 {
                    zlaqr1(
                        3,
                        &h[p(ktop_i, ktop_i, ldh)..],
                        ldh,
                        s_at(2 * m - 1),
                        s_at(2 * m),
                        &mut v[p(1, m, ldv)..],
                    );
                    let mut alpha = v[p(1, m, ldv)];
                    let tau = zlarfg(3, &mut alpha, &mut v[p(2, m, ldv)..], 1);
                    v[p(1, m, ldv)] = tau;
                } else {
                    // Delayed transformation of the row below the bulge
                    // (zlaqr5.f:534-540)
                    let t1 = v[p(1, m, ldv)];
                    let t2 = t1 * v[p(2, m, ldv)].conj();
                    let t3 = t1 * v[p(3, m, ldv)].conj();
                    let refsum = v[p(3, m, ldv)] * h[p(k + 3, k + 2, ldh)];
                    h[p(k + 3, k, ldh)] = -(refsum * t1);
                    h[p(k + 3, k + 1, ldh)] = -(refsum * t2);
                    h[p(k + 3, k + 2, ldh)] =
                        h[p(k + 3, k + 2, ldh)] - refsum * t3;
                    // Reflection to move the bulge one step (zlaqr5.f:545-548)
                    let mut beta = h[p(k + 1, k, ldh)];
                    v[p(2, m, ldv)] = h[p(k + 2, k, ldh)];
                    v[p(3, m, ldv)] = h[p(k + 3, k, ldh)];
                    let tau = zlarfg(3, &mut beta, &mut v[p(2, m, ldv)..], 1);
                    v[p(1, m, ldv)] = tau;
                    // zlaqr5.f:555-606
                    if !h[p(k + 3, k, ldh)].is_zero()
                        || !h[p(k + 3, k + 1, ldh)].is_zero()
                        || h[p(k + 3, k + 2, ldh)].is_zero()
                    {
                        h[p(k + 1, k, ldh)] = beta;
                        h[p(k + 2, k, ldh)] = ZERO;
                        h[p(k + 3, k, ldh)] = ZERO;
                    } else {
                        // Collapsed bulge: try to reintroduce it
                        let mut vt = [ZERO; 3];
                        zlaqr1(
                            3,
                            &h[p(k + 1, k + 1, ldh)..],
                            ldh,
                            s_at(2 * m - 1),
                            s_at(2 * m),
                            &mut vt,
                        );
                        let mut alpha = vt[0];
                        let tau = zlarfg(3, &mut alpha, &mut vt[1..], 1);
                        vt[0] = tau;
                        let t1 = vt[0].conj();
                        let t2 = t1 * vt[1];
                        let t3 = t1 * vt[2];
                        let refsum = h[p(k + 1, k, ldh)]
                            + vt[1].conj() * h[p(k + 2, k, ldh)];
                        if dcabs1(h[p(k + 2, k, ldh)] - refsum * t2)
                            + dcabs1(refsum * t3)
                            > ulp
                                * (dcabs1(h[p(k, k, ldh)])
                                    + dcabs1(h[p(k + 1, k + 1, ldh)])
                                    + dcabs1(h[p(k + 2, k + 2, ldh)]))
                        {
                            h[p(k + 1, k, ldh)] = beta;
                            h[p(k + 2, k, ldh)] = ZERO;
                            h[p(k + 3, k, ldh)] = ZERO;
                        } else {
                            h[p(k + 1, k, ldh)] =
                                h[p(k + 1, k, ldh)] - refsum * t1;
                            h[p(k + 2, k, ldh)] = ZERO;
                            h[p(k + 3, k, ldh)] = ZERO;
                            v[p(1, m, ldv)] = vt[0];
                            v[p(2, m, ldv)] = vt[1];
                            v[p(3, m, ldv)] = vt[2];
                        }
                    }
                }
                // Reflection from the right and the first column of the
                // update from the left (zlaqr5.f:615-637)
                let (v1, v2, v3) =
                    (v[p(1, m, ldv)], v[p(2, m, ldv)], v[p(3, m, ldv)]);
                let t1 = v1;
                let t2 = t1 * v2.conj();
                let t3 = t1 * v3.conj();
                for j in jtop..=kbot_i.min(k + 3) {
                    let refsum = h[p(j, k + 1, ldh)]
                        + v2 * h[p(j, k + 2, ldh)]
                        + v3 * h[p(j, k + 3, ldh)];
                    h[p(j, k + 1, ldh)] = h[p(j, k + 1, ldh)] - refsum * t1;
                    h[p(j, k + 2, ldh)] = h[p(j, k + 2, ldh)] - refsum * t2;
                    h[p(j, k + 3, ldh)] = h[p(j, k + 3, ldh)] - refsum * t3;
                }
                let t1 = v1.conj();
                let t2 = t1 * v2;
                let t3 = t1 * v3;
                let refsum = h[p(k + 1, k + 1, ldh)]
                    + v2.conj() * h[p(k + 2, k + 1, ldh)]
                    + v3.conj() * h[p(k + 3, k + 1, ldh)];
                h[p(k + 1, k + 1, ldh)] = h[p(k + 1, k + 1, ldh)] - refsum * t1;
                h[p(k + 2, k + 1, ldh)] = h[p(k + 2, k + 1, ldh)] - refsum * t2;
                h[p(k + 3, k + 1, ldh)] = h[p(k + 3, k + 1, ldh)] - refsum * t3;
                // zlaqr5.f:648-682
                if k < ktop_i {
                    continue;
                }
                if !h[p(k + 1, k, ldh)].is_zero() {
                    laqr5_vigilant(h, ldh, k, ktop_i, kbot_i, smlnum, ulp);
                }
            }

            // Multiply H by the reflections from the left (zlaqr5.f:687-707)
            let jbot = if accum {
                ndcol.min(kbot_i)
            } else if wantt {
                n_i
            } else {
                kbot_i
            };
            for m in (mtop..=mbot).rev() {
                let k = krcol + 2 * (m - 1);
                let (v1, v2, v3) =
                    (v[p(1, m, ldv)], v[p(2, m, ldv)], v[p(3, m, ldv)]);
                let t1 = v1.conj();
                let t2 = t1 * v2;
                let t3 = t1 * v3;
                for j in ktop_i.max(krcol + 2 * m)..=jbot {
                    let refsum = h[p(k + 1, j, ldh)]
                        + v2.conj() * h[p(k + 2, j, ldh)]
                        + v3.conj() * h[p(k + 3, j, ldh)];
                    h[p(k + 1, j, ldh)] = h[p(k + 1, j, ldh)] - refsum * t1;
                    h[p(k + 2, j, ldh)] = h[p(k + 2, j, ldh)] - refsum * t2;
                    h[p(k + 3, j, ldh)] = h[p(k + 3, j, ldh)] - refsum * t3;
                }
            }

            // Accumulate the orthogonal transformations (zlaqr5.f:711-753)
            if accum {
                for m in (mtop..=mbot).rev() {
                    let k = krcol + 2 * (m - 1);
                    let kms = k - incol;
                    let mut i2 = 1.max(ktop_i - incol);
                    i2 = i2.max(kms - (krcol - incol) + 1);
                    let i4 = kdu.min(krcol + 2 * (mbot - 1) - incol + 5);
                    let (v1, v2, v3) =
                        (v[p(1, m, ldv)], v[p(2, m, ldv)], v[p(3, m, ldv)]);
                    let t1 = v1;
                    let t2 = t1 * v2.conj();
                    let t3 = t1 * v3.conj();
                    for j in i2..=i4 {
                        let refsum = u[p(j, kms + 1, ldu)]
                            + v2 * u[p(j, kms + 2, ldu)]
                            + v3 * u[p(j, kms + 3, ldu)];
                        u[p(j, kms + 1, ldu)] =
                            u[p(j, kms + 1, ldu)] - refsum * t1;
                        u[p(j, kms + 2, ldu)] =
                            u[p(j, kms + 2, ldu)] - refsum * t2;
                        u[p(j, kms + 3, ldu)] =
                            u[p(j, kms + 3, ldu)] - refsum * t3;
                    }
                }
            } else if wantz {
                for m in (mtop..=mbot).rev() {
                    let k = krcol + 2 * (m - 1);
                    let (v1, v2, v3) =
                        (v[p(1, m, ldv)], v[p(2, m, ldv)], v[p(3, m, ldv)]);
                    let t1 = v1;
                    let t2 = t1 * v2.conj();
                    let t3 = t1 * v3.conj();
                    for j in iloz as isize..=ihiz as isize {
                        let refsum = z[p(j, k + 1, ldz)]
                            + v2 * z[p(j, k + 2, ldz)]
                            + v3 * z[p(j, k + 3, ldz)];
                        z[p(j, k + 1, ldz)] = z[p(j, k + 1, ldz)] - refsum * t1;
                        z[p(j, k + 2, ldz)] = z[p(j, k + 2, ldz)] - refsum * t2;
                        z[p(j, k + 3, ldz)] = z[p(j, k + 3, ldz)] - refsum * t3;
                    }
                }
            }
        }

        // Far-from-diagonal updates with the accumulated U
        // (zlaqr5.f:763-808)
        if accum {
            let (jtop, jbot) = if wantt { (1, n_i) } else { (ktop_i, kbot_i) };
            let k1 = 1.max(ktop_i - incol);
            let nu = (kdu - 0.max(ndcol - kbot_i)) - k1 + 1;
            let nuu = usize::try_from(nu).map_err(|_| bad("ZGEMM ", 3))?;
            // Horizontal multiply (zlaqr5.f:776-783)
            let mut jcol = ndcol.min(kbot_i) + 1;
            while jcol <= jbot {
                let jlen = (nh as isize).min(jbot - jcol + 1) as usize;
                zgemm(
                    b'C',
                    b'N',
                    nuu,
                    jlen,
                    nuu,
                    ONE,
                    &u[p(k1, k1, ldu)..],
                    ldu,
                    &h[p(incol + k1, jcol, ldh)..],
                    ldh,
                    ZERO,
                    wh,
                    ldwh,
                )?;
                zlacpy(
                    b'A',
                    nuu,
                    jlen,
                    wh,
                    ldwh,
                    &mut h[p(incol + k1, jcol, ldh)..],
                    ldh,
                );
                jcol += nh as isize;
            }
            // Vertical multiply (zlaqr5.f:787-794)
            let mut jrow = jtop;
            while jrow < ktop_i.max(incol) {
                let jlen = (nv as isize).min(ktop_i.max(incol) - jrow) as usize;
                zgemm(
                    b'N',
                    b'N',
                    jlen,
                    nuu,
                    nuu,
                    ONE,
                    &h[p(jrow, incol + k1, ldh)..],
                    ldh,
                    &u[p(k1, k1, ldu)..],
                    ldu,
                    ZERO,
                    wv,
                    ldwv,
                )?;
                zlacpy(
                    b'A',
                    jlen,
                    nuu,
                    wv,
                    ldwv,
                    &mut h[p(jrow, incol + k1, ldh)..],
                    ldh,
                );
                jrow += nv as isize;
            }
            // Z multiply (zlaqr5.f:798-807)
            if wantz {
                let mut jrow = iloz as isize;
                while jrow <= ihiz as isize {
                    let jlen =
                        (nv as isize).min(ihiz as isize - jrow + 1) as usize;
                    zgemm(
                        b'N',
                        b'N',
                        jlen,
                        nuu,
                        nuu,
                        ONE,
                        &z[p(jrow, incol + k1, ldz)..],
                        ldz,
                        &u[p(k1, k1, ldu)..],
                        ldu,
                        ZERO,
                        wv,
                        ldwv,
                    )?;
                    zlacpy(
                        b'A',
                        jlen,
                        nuu,
                        wv,
                        ldwv,
                        &mut z[p(jrow, incol + k1, ldz)..],
                        ldz,
                    );
                    jrow += nv as isize;
                }
            }
        }
        incol += 2 * nbmps;
    }
    Ok(())
}

/// Workspace query of `ZLAQR3` (`laqr4 = true`, `SRC/zlaqr3.f:320-352`) or
/// `ZLAQR2` (`SRC/zlaqr2.f`): `LWKOPT` for a window of `nw` on
/// `ktop..kbot`.
///
/// # Errors
///
/// Propagates the `ZGEHRD`/`ZUNMHR` query argument checks.
#[allow(clippy::cast_possible_wrap)]
fn zlaqr3_query(
    laqr4: bool,
    ktop: usize,
    kbot: usize,
    nw: usize,
) -> Result<usize, LapackError> {
    let jw = (nw as isize).min(kbot as isize - ktop as isize + 1);
    if jw <= 2 {
        return Ok(1);
    }
    let jw = jw.unsigned_abs();
    // ZGEHRD and ZUNMHR workspace queries (zlaqr3.f:327-334)
    let lwk1 = zgehrd(jw, 1, jw - 1, &mut [], jw, &mut [], -1)?.re;
    let lwk2 = zunmhr(
        b'R',
        b'N',
        jw,
        jw,
        1,
        jw - 1,
        &mut [],
        jw,
        &[],
        &mut [],
        jw,
        -1,
    )?;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let mut lwkopt = jw + (lwk1 as usize).max(lwk2);
    if laqr4 {
        // ZLAQR4 workspace query (zlaqr3.f:338-344)
        let lwk3 = zlaqr0_query(false, jw, 1, jw)?;
        lwkopt = lwkopt.max(lwk3);
    }
    Ok(lwkopt)
}

/// `ZLAQR3` (`laqr4 = true`, `SRC/zlaqr3.f`) or `ZLAQR2` (`SRC/zlaqr2.f`):
/// aggressive early deflation on the trailing `nw x nw` window of the
/// active block `ktop..kbot`. `sh` is the full eigenvalue array; `v`
/// (`ldv`), `t` (`ldt`, `nh` columns) and `wv` (`ldwv`, `nv` rows) are
/// workspace. Returns `(NS, ND)`.
///
/// # Errors
///
/// Propagates errors of the called routines.
#[allow(clippy::cast_possible_wrap, clippy::cast_precision_loss)]
fn zlaqr3(
    laqr4: bool,
    wantt: bool,
    wantz: bool,
    n: usize,
    ktop: usize,
    kbot: usize,
    nw: usize,
    h: &mut [Cplx],
    ldh: usize,
    iloz: usize,
    ihiz: usize,
    z: &mut [Cplx],
    ldz: usize,
    sh: &mut [Cplx],
    v: &mut [Cplx],
    ldv: usize,
    nh: usize,
    t: &mut [Cplx],
    ldt: usize,
    nv: usize,
    wv: &mut [Cplx],
    ldwv: usize,
    lwork: isize,
) -> Result<(usize, usize), LapackError> {
    // Quick returns (zlaqr3.f:356-363)
    if ktop > kbot || nw < 1 {
        return Ok((0, 0));
    }
    // zlaqr3.f:367-370
    let safmin = dlamch::SFMIN;
    let ulp = dlamch::PREC;
    let smlnum = safmin * ((n as f64) / ulp);
    // Deflation window and spike (zlaqr3.f:374-380)
    let jw = nw.min(kbot - ktop + 1);
    let kwtop = kbot - jw + 1;
    let mut s = if kwtop == ktop {
        ZERO
    } else {
        h[ix(kwtop, kwtop - 1, ldh)]
    };
    if kbot == kwtop {
        // 1-by-1 window (zlaqr3.f:386-397)
        sh[kwtop - 1] = h[ix(kwtop, kwtop, ldh)];
        if dcabs1(s) <= fmax(smlnum, ulp * dcabs1(h[ix(kwtop, kwtop, ldh)])) {
            if kwtop > ktop {
                h[ix(kwtop, kwtop - 1, ldh)] = ZERO;
            }
            return Ok((0, 1));
        }
        return Ok((1, 0));
    }
    // Schur form of the window (zlaqr3.f:406-417)
    zlacpy(b'U', jw, jw, &h[ix(kwtop, kwtop, ldh)..], ldh, t, ldt);
    zcopy(
        jw - 1,
        &h[ix(kwtop + 1, kwtop, ldh)..],
        ldh + 1,
        &mut t[ix(2, 1, ldt)..],
        ldt + 1,
    );
    zlaset(b'A', jw, jw, ZERO, ONE, v, ldv);
    // NMIN = ILAENV(12, 'ZLAQR3') = 75
    let infqr = if laqr4 && jw > NMIN75 {
        zlaqr0(
            false,
            true,
            true,
            jw,
            1,
            jw,
            t,
            ldt,
            &mut sh[kwtop - 1..],
            1,
            jw,
            v,
            ldv,
            lwork,
        )?
        .1
    } else {
        zlahqr(
            true,
            true,
            jw,
            1,
            jw,
            t,
            ldt,
            &mut sh[kwtop - 1..],
            1,
            jw,
            v,
            ldv,
        )
    };
    // Deflation detection (zlaqr3.f:421-445)
    let mut ns = jw;
    let mut ilst = infqr + 1;
    for _knt in infqr + 1..=jw {
        // Upstream `FOO` (zlaqr3.f:427-430).
        let mut foo_v = dcabs1(t[ix(ns, ns, ldt)]);
        if foo_v == 0.0 {
            foo_v = dcabs1(s);
        }
        if dcabs1(s) * dcabs1(v[ix(1, ns, ldv)]) <= fmax(smlnum, ulp * foo_v) {
            ns -= 1;
        } else {
            ztrexc(b'V', jw, t, ldt, v, ldv, ns, ilst)?;
            ilst += 1;
        }
    }
    // zlaqr3.f:449-450
    if ns == 0 {
        s = ZERO;
    }
    if ns < jw {
        // Sort the diagonal of T by decreasing magnitude (zlaqr3.f:457-466)
        for i in infqr + 1..=ns {
            let mut ifst = i;
            for j in i + 1..=ns {
                if dcabs1(t[ix(j, j, ldt)]) > dcabs1(t[ix(ifst, ifst, ldt)]) {
                    ifst = j;
                }
            }
            if ifst != i {
                ztrexc(b'V', jw, t, ldt, v, ldv, ifst, i)?;
            }
        }
    }
    // zlaqr3.f:471-473
    for i in infqr + 1..=jw {
        sh[kwtop + i - 2] = t[ix(i, i, ldt)];
    }
    if ns < jw || s.is_zero() {
        // WORK(1:JW-1) holds the ZGEHRD scalar factors.
        let mut tauw = vec![ZERO; jw];
        if ns > 1 && !s.is_zero() {
            // Reflect the spike back into upper triangular form
            // (zlaqr3.f:481-499)
            let mut refl: Vec<Cplx> =
                (1..=ns).map(|i| v[ix(1, i, ldv)].conj()).collect();
            let mut beta = refl[0];
            let tau = zlarfg(ns, &mut beta, &mut refl[1..], 1);
            refl[0] = ONE;
            zlaset(
                b'L',
                jw - 2,
                jw - 2,
                ZERO,
                ZERO,
                &mut t[ix(3, 1, ldt)..],
                ldt,
            );
            let mut wk = vec![ZERO; jw];
            zlarf(b'L', ns, jw, &refl, 1, tau.conj(), t, ldt, &mut wk)?;
            zlarf(b'R', ns, ns, &refl, 1, tau, t, ldt, &mut wk)?;
            zlarf(b'R', jw, ns, &refl, 1, tau, v, ldv, &mut wk)?;
            zgehrd(jw, 1, ns, t, ldt, &mut tauw, lwork - jw as isize)?;
        }
        // Copy the updated window back (zlaqr3.f:504-508)
        if kwtop > 1 {
            h[ix(kwtop, kwtop - 1, ldh)] = s * v[ix(1, 1, ldv)].conj();
        }
        zlacpy(b'U', jw, jw, t, ldt, &mut h[ix(kwtop, kwtop, ldh)..], ldh);
        zcopy(
            jw - 1,
            &t[ix(2, 1, ldt)..],
            ldt + 1,
            &mut h[ix(kwtop + 1, kwtop, ldh)..],
            ldh + 1,
        );
        // Accumulate the orthogonal matrix (zlaqr3.f:513-515)
        if ns > 1 && !s.is_zero() {
            zunmhr(
                b'R',
                b'N',
                jw,
                ns,
                1,
                ns,
                t,
                ldt,
                &tauw,
                v,
                ldv,
                lwork - jw as isize,
            )?;
        }
        // Update the vertical slab of H (zlaqr3.f:519-529)
        let ltop = if wantt { 1 } else { ktop };
        let mut krow = ltop;
        while krow < kwtop {
            let kln = nv.min(kwtop - krow);
            zgemm(
                b'N',
                b'N',
                kln,
                jw,
                jw,
                ONE,
                &h[ix(krow, kwtop, ldh)..],
                ldh,
                v,
                ldv,
                ZERO,
                wv,
                ldwv,
            )?;
            zlacpy(
                b'A',
                kln,
                jw,
                wv,
                ldwv,
                &mut h[ix(krow, kwtop, ldh)..],
                ldh,
            );
            krow += nv;
        }
        // Update the horizontal slab of H (zlaqr3.f:533-541)
        if wantt {
            let mut kcol = kbot + 1;
            while kcol <= n {
                let kln = nh.min(n - kcol + 1);
                zgemm(
                    b'C',
                    b'N',
                    jw,
                    kln,
                    jw,
                    ONE,
                    v,
                    ldv,
                    &h[ix(kwtop, kcol, ldh)..],
                    ldh,
                    ZERO,
                    t,
                    ldt,
                )?;
                zlacpy(
                    b'A',
                    jw,
                    kln,
                    t,
                    ldt,
                    &mut h[ix(kwtop, kcol, ldh)..],
                    ldh,
                );
                kcol += nh;
            }
        }
        // Update the vertical slab of Z (zlaqr3.f:545-553)
        if wantz {
            let mut krow = iloz;
            while krow <= ihiz {
                let kln = nv.min(ihiz - krow + 1);
                zgemm(
                    b'N',
                    b'N',
                    kln,
                    jw,
                    jw,
                    ONE,
                    &z[ix(krow, kwtop, ldz)..],
                    ldz,
                    v,
                    ldv,
                    ZERO,
                    wv,
                    ldwv,
                )?;
                zlacpy(
                    b'A',
                    kln,
                    jw,
                    wv,
                    ldwv,
                    &mut z[ix(krow, kwtop, ldz)..],
                    ldz,
                );
                krow += nv;
            }
        }
    }
    // zlaqr3.f:558-566
    let nd = jw - ns;
    Ok((ns - infqr, nd))
}

/// Workspace query of `ZLAQR0` (`laqr0 = true`, `SRC/zlaqr0.f:321-392`)
/// or `ZLAQR4` (`SRC/zlaqr4.f`): `LWKOPT`.
///
/// # Errors
///
/// Propagates the `ZLAQR3`/`ZLAQR2` query errors.
#[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
fn zlaqr0_query(
    laqr0: bool,
    n: usize,
    ilo: usize,
    ihi: usize,
) -> Result<usize, LapackError> {
    if n <= NTINY {
        return Ok(1);
    }
    let (nwr, nsr) = laqr0_nwr_nsr(n, ilo, ihi);
    // zlaqr0.f:379-385
    let lw3 = zlaqr3_query(laqr0, ilo, ihi, nwr + 1)?;
    Ok((3 * nsr / 2).max(lw3))
}

/// `NWR` and `NSR` of `ZLAQR0`/`ZLAQR4` (`zlaqr0.f:362-373`).
#[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
fn laqr0_nwr_nsr(n: usize, ilo: usize, ihi: usize) -> (usize, usize) {
    let nh = ihi as isize - ilo as isize + 1;
    let ni = n as isize;
    let mut nwr = iparmq_nw(nh.max(0) as usize) as isize;
    nwr = 2.max(nwr);
    nwr = nh.min((ni - 1) / 3).min(nwr);
    let mut nsr = iparmq_ns(nh.max(0) as usize) as isize;
    nsr = nsr.min((ni - 3) / 6).min(nh - 1);
    nsr = 2.max(nsr - nsr % 2);
    (nwr.max(0) as usize, nsr as usize)
}

/// `ZLAQR0` (`laqr0 = true`, `SRC/zlaqr0.f`) or `ZLAQR4` (`SRC/zlaqr4.f`):
/// Schur factorization of the upper Hessenberg `H` by the small-bulge
/// multishift QR algorithm with aggressive early deflation. Workspace is
/// allocated here; `lwork` sets the window and shift limits as upstream
/// (`zlaqr0.f:414-421`), and `lwork = -1` is a query. Returns
/// `(LWKOPT, INFO)`.
///
/// The `V`, `T`, `WV`, `U` and `WH` workspaces that upstream places in the
/// strictly lower triangle of `H` (`zlaqr0.f:506-517`, `661-673`) are
/// copied out of `H` before the call and back after it; upstream keeps
/// these blocks disjoint from each other and from every entry of `H` the
/// call reads or writes, so the copies reproduce the in-place updates.
///
/// # Errors
///
/// Propagates errors of the called routines.
#[allow(
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
pub fn zlaqr0(
    laqr0: bool,
    wantt: bool,
    wantz: bool,
    n: usize,
    ilo: usize,
    ihi: usize,
    h: &mut [Cplx],
    ldh: usize,
    w: &mut [Cplx],
    iloz: usize,
    ihiz: usize,
    z: &mut [Cplx],
    ldz: usize,
    lwork: isize,
) -> Result<(usize, usize), LapackError> {
    const KEXNW: isize = 5;
    const KEXSH: isize = 6;
    const WILK1: f64 = 0.75;
    // zlaqr0.f:321-334
    if n == 0 {
        return Ok((1, 0));
    }
    if n <= NTINY {
        let mut info = 0;
        if lwork != -1 {
            info = zlahqr(
                wantt, wantz, n, ilo, ihi, h, ldh, w, iloz, ihiz, z, ldz,
            );
        }
        return Ok((1, info));
    }
    // zlaqr0.f:362-392
    let (nwr, nsr) = laqr0_nwr_nsr(n, ilo, ihi);
    let lwkopt = (3 * nsr / 2).max(zlaqr3_query(laqr0, ilo, ihi, nwr + 1)?);
    if lwork == -1 {
        return Ok((lwkopt, 0));
    }
    let (nwr, nsr) = (nwr as isize, nsr as isize);
    // ILAENV(12/14/16) (zlaqr0.f:396-409)
    let nmin = NTINY.max(NMIN75) as isize;
    let nibble: isize = 14;
    let kacc22 = iparmq_kacc22(ihi + 1 - ilo).min(2);
    // zlaqr0.f:414-433
    let ni = n as isize;
    let nwmax = ((ni - 1) / 3).min(lwork / 2);
    let mut nw = nwmax;
    let mut nsmax = ((ni - 3) / 6).min(2 * lwork / 3);
    nsmax -= nsmax % 2;
    let mut ndfl: isize = 1;
    let itmax = 30.max(2 * KEXSH) * 10.max(ihi as isize - ilo as isize + 1);
    let mut kbot = ihi as isize;
    let mut ndec: isize = -1;
    let ilo_i = ilo as isize;
    let mut zdum = [ZERO; 1];

    let mut done = false;
    for _it in 1..=itmax {
        // zlaqr0.f:441-452
        if kbot < ilo_i {
            done = true;
            break;
        }
        let mut k = kbot;
        while k > ilo_i {
            if h[p(k, k - 1, ldh)].is_zero() {
                break;
            }
            k -= 1;
        }
        let ktop = k;
        // Deflation window size (zlaqr0.f:470-493)
        let nh = kbot - ktop + 1;
        let nwupbd = nh.min(nwmax);
        if ndfl < KEXNW {
            nw = nwupbd.min(nwr);
        } else {
            nw = nwupbd.min(2 * nw);
        }
        if nw < nwmax {
            if nw >= nh - 1 {
                nw = nh;
            } else {
                let kwtop = kbot - nw + 1;
                if dcabs1(h[p(kwtop, kwtop - 1, ldh)])
                    > dcabs1(h[p(kwtop - 1, kwtop - 2, ldh)])
                {
                    nw += 1;
                }
            }
        }
        if ndfl < KEXNW {
            ndec = -1;
        } else if ndec >= 0 || nw >= nwupbd {
            ndec += 1;
            if nw - ndec < 2 {
                ndec = 0;
            }
            nw -= ndec;
        }
        // Aggressive early deflation (zlaqr0.f:506-525)
        let nwu = nw as usize;
        let kv = n - nwu + 1;
        let kt = nwu + 1;
        let nho = (n - nwu - 1) - kt + 1;
        let kwv = nwu + 2;
        let nve = (n - nwu) - kwv + 1;
        let mut vb = get_blk(h, ldh, kv, 1, nwu, nwu);
        let mut tb = get_blk(h, ldh, kv, kt, nwu, nho);
        let mut wvb = get_blk(h, ldh, kwv, 1, nve, nwu);
        let (ls, ld) = zlaqr3(
            laqr0,
            wantt,
            wantz,
            n,
            ktop as usize,
            kbot as usize,
            nwu,
            h,
            ldh,
            iloz,
            ihiz,
            z,
            ldz,
            w,
            &mut vb,
            nwu.max(1),
            nho,
            &mut tb,
            nwu.max(1),
            nve,
            &mut wvb,
            nve.max(1),
            lwork,
        )?;
        put_blk(h, ldh, kv, 1, nwu, nwu, &vb);
        put_blk(h, ldh, kv, kt, nwu, nho, &tb);
        put_blk(h, ldh, kwv, 1, nve, nwu, &wvb);
        let (ls, ld) = (ls as isize, ld as isize);
        kbot -= ld;
        let mut ks = kbot - ls + 1;
        // Skip the sweep when AED deflated enough (zlaqr0.f:533-534)
        if ld == 0
            || (100 * ld <= nw * nibble && kbot - ktop + 1 > nmin.min(nwmax))
        {
            // zlaqr0.f:540-541
            let mut ns = nsmax.min(nsr).min(2.max(kbot - ktop));
            ns -= ns % 2;
            if ndfl % KEXSH == 0 {
                // Exceptional shifts (zlaqr0.f:550-555; zlaqr0.o +0xb60..+0xba3)
                ks = kbot - ns + 1;
                let mut i = kbot;
                while i > ks {
                    let iu = i as usize;
                    let h_diag = h[ix(iu, iu, ldh)];
                    let h_sub = h[ix(iu, iu - 1, ldh)];
                    let shift = f_mul_mesa(
                        f_add_mesa(h_sub.re.abs(), h_sub.im.abs()),
                        WILK1,
                    );
                    w[iu - 1] = Cplx::new(
                        f_add_mesa(shift, h_diag.re),
                        f_add_mesa(0.0, h_diag.im),
                    );
                    w[iu - 2] = w[iu - 1];
                    i -= 2;
                }
            } else {
                if kbot - ks < ns / 2 {
                    // Shifts from a trailing principal submatrix
                    // (zlaqr0.f:565-578)
                    ks = kbot - ns + 1;
                    let nsu = ns as usize;
                    let ksu = ks as usize;
                    let kt = n - nsu + 1;
                    let mut hb = get_blk(h, ldh, ksu, ksu, nsu, nsu);
                    let inf = if laqr0 && ns > nmin {
                        zlaqr0(
                            false,
                            false,
                            false,
                            nsu,
                            1,
                            nsu,
                            &mut hb,
                            nsu,
                            &mut w[ksu - 1..],
                            1,
                            1,
                            &mut zdum,
                            1,
                            lwork,
                        )?
                        .1
                    } else {
                        zlahqr(
                            false,
                            false,
                            nsu,
                            1,
                            nsu,
                            &mut hb,
                            nsu,
                            &mut w[ksu - 1..],
                            1,
                            1,
                            &mut zdum,
                            1,
                        )
                    };
                    put_blk(h, ldh, kt, 1, nsu, nsu, &hb);
                    ks += inf as isize;
                    if ks >= kbot {
                        // 2-by-2 fallback (zlaqr0.f:588-602; zlaqr0.o +0xf06..+0x11e6)
                        let kb = kbot as usize;
                        let h00 = h[ix(kb - 1, kb - 1, ldh)];
                        let h10 = h[ix(kb, kb - 1, ldh)];
                        let h01 = h[ix(kb - 1, kb, ldh)];
                        let h11 = h[ix(kb, kb, ldh)];
                        let abs1 = |z: Cplx| f_add_mesa(z.re.abs(), z.im.abs());
                        let s = f_add_mesa(
                            f_add_mesa(
                                f_add_mesa(abs1(h00), abs1(h10)),
                                abs1(h01),
                            ),
                            abs1(h11),
                        );
                        let ratio = f_div_mesa(0.0, s);
                        let div = f_add_mesa(f_mul_mesa(ratio, 0.0), s);
                        let div_s = |z: Cplx| {
                            Cplx::new(
                                f_div_mesa(
                                    f_add_mesa(f_mul_mesa(z.im, ratio), z.re),
                                    div,
                                ),
                                f_div_mesa(
                                    f_sub_mesa(z.im, f_mul_mesa(z.re, ratio)),
                                    div,
                                ),
                            )
                        };
                        let aa = div_s(h00);
                        let cc = div_s(h10);
                        let bb = div_s(h01);
                        let dd = div_s(h11);
                        let sum_re = f_add_mesa(aa.re, dd.re);
                        let sum_im = f_add_mesa(aa.im, dd.im);
                        let tr2 = Cplx::new(
                            f_mul_mesa(
                                f_add_mesa(f_mul_mesa(sum_im, 0.0), sum_re),
                                0.5,
                            ),
                            f_mul_mesa(
                                f_sub_mesa(sum_im, f_mul_mesa(sum_re, 0.0)),
                                0.5,
                            ),
                        );
                        let a_t = Cplx::new(
                            f_sub_mesa(aa.re, tr2.re),
                            f_sub_mesa(aa.im, tr2.im),
                        );
                        let d_t = Cplx::new(
                            f_sub_mesa(dd.re, tr2.re),
                            f_sub_mesa(dd.im, tr2.im),
                        );
                        let p1 = Cplx::new(
                            f_sub_mesa(
                                f_mul_mesa(a_t.re, d_t.re),
                                f_mul_mesa(a_t.im, d_t.im),
                            ),
                            f_add_mesa(
                                f_mul_mesa(a_t.re, d_t.im),
                                f_mul_mesa(a_t.im, d_t.re),
                            ),
                        );
                        let p2 = Cplx::new(
                            f_sub_mesa(
                                f_mul_mesa(cc.re, bb.re),
                                f_mul_mesa(cc.im, bb.im),
                            ),
                            f_add_mesa(
                                f_mul_mesa(cc.re, bb.im),
                                f_mul_mesa(cc.im, bb.re),
                            ),
                        );
                        let neg_det = Cplx::new(
                            -f_sub_mesa(p1.re, p2.re),
                            -f_sub_mesa(p1.im, p2.im),
                        );
                        let rtdisc = crmath::sqrt_c(neg_det);
                        let sum = Cplx::new(
                            f_add_mesa(tr2.re, rtdisc.re),
                            f_add_mesa(tr2.im, rtdisc.im),
                        );
                        w[kb - 2] = Cplx::new(
                            f_sub_mesa(
                                f_mul_mesa(s, sum.re),
                                f_mul_mesa(sum.im, 0.0),
                            ),
                            f_add_mesa(
                                f_mul_mesa(sum.im, s),
                                f_mul_mesa(sum.re, 0.0),
                            ),
                        );
                        let diff = Cplx::new(
                            f_sub_mesa(tr2.re, rtdisc.re),
                            f_sub_mesa(tr2.im, rtdisc.im),
                        );
                        w[kb - 1] = Cplx::new(
                            f_sub_mesa(
                                f_mul_mesa(s, diff.re),
                                f_mul_mesa(diff.im, 0.0),
                            ),
                            f_add_mesa(
                                f_mul_mesa(s, diff.im),
                                f_mul_mesa(diff.re, 0.0),
                            ),
                        );
                        ks = kbot - 1;
                    }
                }
                if kbot - ks + 1 > ns {
                    // Sort the shifts by decreasing magnitude
                    // (zlaqr0.f:610-625)
                    let mut sorted = false;
                    let mut k = kbot;
                    while k > ks {
                        if sorted {
                            break;
                        }
                        sorted = true;
                        for i in ks..k {
                            let iu = i as usize;
                            if dcabs1(w[iu - 1]) < dcabs1(w[iu]) {
                                sorted = false;
                                w.swap(iu - 1, iu);
                            }
                        }
                        k -= 1;
                    }
                }
            }
            // Use only one of a pair of shifts for a 2-by-2 (zlaqr0.f:632-639)
            if kbot - ks + 1 == 2 {
                let kb = kbot as usize;
                let hkk = h[ix(kb, kb, ldh)];
                if dcabs1(w[kb - 1] - hkk) < dcabs1(w[kb - 2] - hkk) {
                    w[kb - 2] = w[kb - 1];
                } else {
                    w[kb - 1] = w[kb - 2];
                }
            }
            // zlaqr0.f:646-648
            ns = ns.min(kbot - ks + 1);
            ns -= ns % 2;
            ks = kbot - ns + 1;
            // Small-bulge multishift sweep (zlaqr0.f:661-673)
            let nsu = ns as usize;
            let kdu = 2 * nsu;
            let ku = n - kdu + 1;
            let kwh = kdu + 1;
            let nho = (n - kdu + 1 - 4) - (kdu + 1) + 1;
            let kwv = kdu + 4;
            let nve = n - kdu - kwv + 1;
            let mut vw = vec![ZERO; 3 * (nsu / 2).max(1)];
            let mut ub = get_blk(h, ldh, ku, 1, kdu, kdu);
            let mut wvb = get_blk(h, ldh, kwv, 1, nve, kdu);
            let mut whb = get_blk(h, ldh, ku, kwh, kdu, nho);
            let ksu = ks as usize;
            zlaqr5(
                wantt,
                wantz,
                kacc22,
                n,
                ktop as usize,
                kbot as usize,
                nsu,
                &w[ksu - 1..],
                h,
                ldh,
                iloz,
                ihiz,
                z,
                ldz,
                &mut vw,
                3,
                &mut ub,
                kdu.max(1),
                nve,
                &mut wvb,
                nve.max(1),
                nho,
                &mut whb,
                kdu.max(1),
            )?;
            put_blk(h, ldh, ku, 1, kdu, kdu, &ub);
            put_blk(h, ldh, kwv, 1, nve, kdu, &wvb);
            put_blk(h, ldh, ku, kwh, kdu, nho, &whb);
        }
        // zlaqr0.f:678-682
        if ld > 0 {
            ndfl = 1;
        } else {
            ndfl += 1;
        }
    }
    // Iteration limit (zlaqr0.f:690)
    let info = if done { 0 } else { kbot.max(0) as usize };
    Ok((lwkopt, info))
}
