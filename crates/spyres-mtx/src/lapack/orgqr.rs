// SPDX-License-Identifier: GPL-3.0-or-later
//! Reference LAPACK 3.12.0 `DORG2R` and `DORGQR` (`SRC/dorg2r.f`,
//! `SRC/dorgqr.f`), double precision, as the MESA SDK `26.6.1` builds them
//! (`gfortran -O2 -fPIC`). `DORGQR` includes the blocked path with the block
//! size reduced to fit `LWORK`, which `DORGHR` reaches from `DGEEV` for the
//! RSP linear analysis (`#814`).

use spyres_math::f_sub_mesa;
use super::aux::dlarf;
use super::blas::dscal;
use super::larfb::{dlarfb, dlarft};
use super::{ix, LapackError};

/// `ILAENV(1, 'DORGQR', ...)` (`ilaenv.f:405-410`).
const NB_ORGQR: usize = 32;
/// `ILAENV(2, 'DORGQR', ...)` (`ilaenv.f:572-577`).
const NBMIN_ORGQR: usize = 2;
/// `ILAENV(3, 'DORGQR', ...)` (`ilaenv.f:649-654`).
const NX_ORGQR: usize = 128;

fn bad(routine: &'static str, info: i32) -> LapackError {
    LapackError::IllegalArgument { routine, info }
}

/// `DORG2R` (`SRC/dorg2r.f:113-182`): form the `m x n` `Q` with orthonormal columns
/// from `k` reflectors. `work` needs `n` entries.
///
/// # Errors
///
/// Propagates `DLARF` errors.
pub fn dorg2r(
    m: usize,
    n: usize,
    k: usize,
    a: &mut [f64],
    lda: usize,
    tau: &[f64],
    work: &mut [f64],
) -> Result<(), LapackError> {
    if n == 0 {
        return Ok(());
    }
    for j in k + 1..=n {
        for l in 1..=m {
            a[ix(l, j, lda)] = 0.0;
        }
        a[ix(j, j, lda)] = 1.0;
    }
    for i in (1..=k).rev() {
        if i < n {
            a[ix(i, i, lda)] = 1.0;
            let v: Vec<f64> = a[ix(i, i, lda)..ix(m, i, lda) + 1].to_vec();
            dlarf(
                b'L',
                m - i + 1,
                n - i,
                &v,
                1,
                tau[i - 1],
                &mut a[ix(i, i + 1, lda)..],
                lda,
                work,
            )?;
        }
        if i < m {
            dscal(m - i, -tau[i - 1], &mut a[ix(i + 1, i, lda)..], 1);
        }
        a[ix(i, i, lda)] = f_sub_mesa(1.0, tau[i - 1]);
        for l in 1..i {
            a[ix(l, i, lda)] = 0.0;
        }
    }
    Ok(())
}

/// `DORGQR` (`SRC/dorgqr.f:127-287`): form the `m x n` `Q` with orthonormal
/// columns from `k` elementary reflectors of `DGEQRF`. Returns `WORK(1)`.
///
/// When `LWORK` is below the optimal `N*NB`, the block size is reduced to
/// `LWORK/N` (`dorgqr.f:209-216`). Upstream keeps the triangular factor in
/// `WORK(1:IB,1:IB)` and gives `DLARFB` the workspace `WORK(IB+1)` with the
/// same leading dimension; both are scratch written before they are read
/// (`dlarft.f`, `dlarfb.f:251-252, 306-307`), so they are separate
/// temporaries here. Leading dimensions do not enter the arithmetic.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream (`dorgqr.f:165-186`);
/// propagates `DORG2R`, `DLARFT` and `DLARFB` errors.
#[allow(clippy::cast_precision_loss, clippy::cast_sign_loss)]
pub fn dorgqr(
    m: usize,
    n: usize,
    k: usize,
    a: &mut [f64],
    lda: usize,
    tau: &[f64],
    lwork: isize,
) -> Result<f64, LapackError> {
    let mut nb = NB_ORGQR;
    let lwkopt = (n.max(1) * nb) as f64;
    let lquery = lwork == -1;
    if n > m {
        return Err(bad("DORGQR", -2));
    } else if k > n {
        return Err(bad("DORGQR", -3));
    } else if lda < m.max(1) {
        return Err(bad("DORGQR", -5));
    } else if lwork < n.max(1) as isize && !lquery {
        return Err(bad("DORGQR", -8));
    }
    if lquery {
        return Ok(lwkopt);
    }
    if n == 0 {
        return Ok(1.0);
    }
    // dorgqr.f:195-218
    let mut nbmin = 2_usize;
    let mut nx = 0_usize;
    let mut iws = n;
    let mut ldwork = n;
    if nb > 1 && nb < k {
        nx = NX_ORGQR;
        if nx < k {
            ldwork = n;
            iws = ldwork * nb;
            if (lwork as usize) < iws {
                nb = lwork as usize / ldwork;
                nbmin = NBMIN_ORGQR;
            }
        }
    }
    // dorgqr.f:220-237
    let (ki, kk);
    if nb >= nbmin && nb < k && nx < k {
        ki = ((k - nx - 1) / nb) * nb;
        kk = k.min(ki + nb);
        for j in kk + 1..=n {
            for i in 1..=kk {
                a[ix(i, j, lda)] = 0.0;
            }
        }
    } else {
        ki = 0;
        kk = 0;
    }
    let mut work = vec![0.0_f64; n.max(1)];
    // dorgqr.f:241-243
    if kk < n {
        dorg2r(
            m - kk,
            n - kk,
            k - kk,
            &mut a[ix(kk + 1, kk + 1, lda)..],
            lda,
            &tau[kk..],
            &mut work,
        )?;
    }
    // dorgqr.f:245-284
    if kk > 0 {
        let mut tbuf = vec![0.0_f64; nb * nb];
        let mut wbuf = vec![0.0_f64; ldwork * nb];
        let mut i = ki + 1;
        loop {
            let ib = nb.min(k - i + 1);
            if i + ib <= n {
                dlarft(
                    b'F',
                    b'C',
                    m - i + 1,
                    ib,
                    &a[ix(i, i, lda)..],
                    lda,
                    &tau[i - 1..],
                    &mut tbuf,
                    nb,
                )?;
                // V = A(I,I) (columns I..I+IB-1) and C = A(I,I+IB) are
                // disjoint column ranges.
                let (left, right) = a.split_at_mut(ix(1, i + ib, lda));
                dlarfb(
                    b'L',
                    b'N',
                    b'F',
                    b'C',
                    m - i + 1,
                    n - i - ib + 1,
                    ib,
                    &left[ix(i, i, lda)..],
                    lda,
                    &tbuf,
                    nb,
                    &mut right[i - 1..],
                    lda,
                    &mut wbuf,
                    ldwork,
                )?;
            }
            dorg2r(
                m - i + 1,
                ib,
                ib,
                &mut a[ix(i, i, lda)..],
                lda,
                &tau[i - 1..],
                &mut work,
            )?;
            for j in i..i + ib {
                for l in 1..i {
                    a[ix(l, j, lda)] = 0.0;
                }
            }
            if i <= nb {
                break;
            }
            i -= nb;
        }
    }
    Ok(iws as f64)
}
