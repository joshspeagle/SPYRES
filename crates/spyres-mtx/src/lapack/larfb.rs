// SPDX-License-Identifier: GPL-3.0-or-later
//! Reference LAPACK 3.12.0 block reflector routines (`SRC/dlarft.f`,
//! `SRC/dlarfb.f`), double precision, as the MESA SDK `26.6.1` builds them
//! (`gfortran -O2 -fPIC`). They are reached by the blocked paths of `DORGQR`
//! and `DORMQR` that `DGEEV` takes for the RSP linear analysis (`#814`).

use super::blas::{dcopy, dgemm, dgemv, dtrmm, dtrmv};
use super::{ix, lsame, LapackError};


/// `DLARFT` (`SRC/dlarft.f:161-323`): form the `k x k` triangular factor
/// `T` of a block reflector `H = I - V*T*V**T`, for both `DIRECT` and both
/// `STOREV` values.
///
/// # Errors
///
/// Propagates [`dgemv`] and [`dtrmv`] errors.
#[allow(clippy::many_single_char_names, clippy::float_cmp)]
pub fn dlarft(
    direct: u8,
    storev: u8,
    n: usize,
    k: usize,
    v: &[f64],
    ldv: usize,
    tau: &[f64],
    t: &mut [f64],
    ldt: usize,
) -> Result<(), LapackError> {
    if n == 0 {
        return Ok(());
    }
    if lsame(direct, b'F') {
        // dlarft.f:199-250
        let mut prevlastv = n;
        for i in 1..=k {
            prevlastv = prevlastv.max(i);
            if tau[i - 1] == 0.0 {
                for j in 1..=i {
                    t[ix(j, i, ldt)] = 0.0;
                }
            } else {
                // `DO LASTV = N, I+1, -1 ... EXIT` leaves LASTV = I when
                // the loop runs to completion.
                let mut lastv = i;
                if lsame(storev, b'C') {
                    for lv in (i + 1..=n).rev() {
                        if v[ix(lv, i, ldv)] != 0.0 {
                            lastv = lv;
                            break;
                        }
                    }
                    for j in 1..i {
                        t[ix(j, i, ldt)] = -tau[i - 1] * v[ix(i, j, ldv)];
                    }
                    let jj = lastv.min(prevlastv);
                    dgemv(
                        b'T',
                        jj - i,
                        i - 1,
                        -tau[i - 1],
                        &v[ix(i + 1, 1, ldv)..],
                        ldv,
                        &v[ix(i + 1, i, ldv)..],
                        1,
                        1.0,
                        &mut t[ix(1, i, ldt)..],
                        1,
                    )?;
                } else {
                    for lv in (i + 1..=n).rev() {
                        if v[ix(i, lv, ldv)] != 0.0 {
                            lastv = lv;
                            break;
                        }
                    }
                    for j in 1..i {
                        t[ix(j, i, ldt)] = -tau[i - 1] * v[ix(j, i, ldv)];
                    }
                    let jj = lastv.min(prevlastv);
                    dgemv(
                        b'N',
                        i - 1,
                        jj - i,
                        -tau[i - 1],
                        &v[ix(1, i + 1, ldv)..],
                        ldv,
                        &v[ix(i, i + 1, ldv)..],
                        ldv,
                        1.0,
                        &mut t[ix(1, i, ldt)..],
                        1,
                    )?;
                }
                // DTRMV('Upper','No transpose','Non-unit', I-1, T, LDT,
                // T(1,I), 1): A is columns 1..I-1 of T and x is column I,
                // disjoint in memory.
                let (t_a, t_x) = t.split_at_mut(ix(1, i, ldt));
                dtrmv(b'U', b'N', b'N', i - 1, t_a, ldt, t_x, 1)?;
                t[ix(i, i, ldt)] = tau[i - 1];
                if i > 1 {
                    prevlastv = prevlastv.max(lastv);
                } else {
                    prevlastv = lastv;
                }
            }
        }
    } else {
        // dlarft.f:251-321
        let mut prevlastv = 1_usize;
        for i in (1..=k).rev() {
            if tau[i - 1] == 0.0 {
                for j in i..=k {
                    t[ix(j, i, ldt)] = 0.0;
                }
            } else {
                if i < k {
                    // `DO LASTV = 1, I-1 ... EXIT` leaves LASTV = I when
                    // the loop runs to completion.
                    let mut lastv = i;
                    if lsame(storev, b'C') {
                        for lv in 1..i {
                            if v[ix(lv, i, ldv)] != 0.0 {
                                lastv = lv;
                                break;
                            }
                        }
                        for j in i + 1..=k {
                            t[ix(j, i, ldt)] =
                                -tau[i - 1] * v[ix(n - k + i, j, ldv)];
                        }
                        let jj = lastv.max(prevlastv);
                        dgemv(
                            b'T',
                            n - k + i - jj,
                            k - i,
                            -tau[i - 1],
                            &v[ix(jj, i + 1, ldv)..],
                            ldv,
                            &v[ix(jj, i, ldv)..],
                            1,
                            1.0,
                            &mut t[ix(i + 1, i, ldt)..],
                            1,
                        )?;
                    } else {
                        for lv in 1..i {
                            if v[ix(i, lv, ldv)] != 0.0 {
                                lastv = lv;
                                break;
                            }
                        }
                        for j in i + 1..=k {
                            t[ix(j, i, ldt)] =
                                -tau[i - 1] * v[ix(j, n - k + i, ldv)];
                        }
                        let jj = lastv.max(prevlastv);
                        dgemv(
                            b'N',
                            k - i,
                            n - k + i - jj,
                            -tau[i - 1],
                            &v[ix(i + 1, jj, ldv)..],
                            ldv,
                            &v[ix(i, jj, ldv)..],
                            ldv,
                            1.0,
                            &mut t[ix(i + 1, i, ldt)..],
                            1,
                        )?;
                    }
                    // DTRMV('Lower','No transpose','Non-unit', K-I,
                    // T(I+1,I+1), LDT, T(I+1,I), 1): x lies in column I and
                    // A starts at column I+1, disjoint in memory.
                    let (t_x, t_a) = t.split_at_mut(ix(1, i + 1, ldt));
                    dtrmv(
                        b'L',
                        b'N',
                        b'N',
                        k - i,
                        &t_a[i..],
                        ldt,
                        &mut t_x[ix(i + 1, i, ldt)..],
                        1,
                    )?;
                    if i > 1 {
                        prevlastv = prevlastv.min(lastv);
                    } else {
                        prevlastv = lastv;
                    }
                }
                t[ix(i, i, ldt)] = tau[i - 1];
            }
        }
    }
    Ok(())
}

/// `DLARFB` (`SRC/dlarfb.f:195-709`): apply a block reflector `H` or
/// `H**T` to `C` from the left or the right, for every `STOREV`/`DIRECT`
/// combination (`STOREV = 'C'`, `DIRECT = 'F'` at `dlarfb.f:243-358`, the
/// others in [`dlarfb_other`]).
///
/// # Errors
///
/// Propagates BLAS errors.
#[allow(clippy::many_single_char_names)]
pub fn dlarfb(
    side: u8,
    trans: u8,
    direct: u8,
    storev: u8,
    m: usize,
    n: usize,
    k: usize,
    v: &[f64],
    ldv: usize,
    t: &[f64],
    ldt: usize,
    c: &mut [f64],
    ldc: usize,
    work: &mut [f64],
    ldwork: usize,
) -> Result<(), LapackError> {
    if m == 0 || n == 0 {
        return Ok(());
    }
    let transt = if lsame(trans, b'N') { b'T' } else { b'N' };
    if !lsame(storev, b'C') || !lsame(direct, b'F') {
        return dlarfb_other(
            side, trans, transt, direct, storev, m, n, k, v, ldv, t, ldt, c,
            ldc, work, ldwork,
        );
    }
    if lsame(side, b'L') {
        // Form H * C or H**T * C (dlarfb.f:249-303)
        for j in 1..=k {
            dcopy(
                n,
                &c[ix(j, 1, ldc)..],
                ldc,
                &mut work[ix(1, j, ldwork)..],
                1,
            );
        }
        dtrmm(b'R', b'L', b'N', b'U', n, k, 1.0, v, ldv, work, ldwork)?;
        if m > k {
            dgemm(
                b'T',
                b'N',
                n,
                k,
                m - k,
                1.0,
                &c[ix(k + 1, 1, ldc)..],
                ldc,
                &v[ix(k + 1, 1, ldv)..],
                ldv,
                1.0,
                work,
                ldwork,
            )?;
        }
        dtrmm(b'R', b'U', transt, b'N', n, k, 1.0, t, ldt, work, ldwork)?;
        if m > k {
            dgemm(
                b'N',
                b'T',
                m - k,
                n,
                k,
                -1.0,
                &v[ix(k + 1, 1, ldv)..],
                ldv,
                work,
                ldwork,
                1.0,
                &mut c[ix(k + 1, 1, ldc)..],
                ldc,
            )?;
        }
        dtrmm(b'R', b'L', b'T', b'U', n, k, 1.0, v, ldv, work, ldwork)?;
        for j in 1..=k {
            for i in 1..=n {
                c[ix(j, i, ldc)] = c[ix(j, i, ldc)] - work[ix(i, j, ldwork)];
            }
        }
    } else if lsame(side, b'R') {
        // Form C * H or C * H**T (dlarfb.f:304-338)
        for j in 1..=k {
            dcopy(m, &c[ix(1, j, ldc)..], 1, &mut work[ix(1, j, ldwork)..], 1);
        }
        dtrmm(b'R', b'L', b'N', b'U', m, k, 1.0, v, ldv, work, ldwork)?;
        if n > k {
            dgemm(
                b'N',
                b'N',
                m,
                k,
                n - k,
                1.0,
                &c[ix(1, k + 1, ldc)..],
                ldc,
                &v[ix(k + 1, 1, ldv)..],
                ldv,
                1.0,
                work,
                ldwork,
            )?;
        }
        dtrmm(b'R', b'U', trans, b'N', m, k, 1.0, t, ldt, work, ldwork)?;
        if n > k {
            dgemm(
                b'N',
                b'T',
                m,
                n - k,
                k,
                -1.0,
                work,
                ldwork,
                &v[ix(k + 1, 1, ldv)..],
                ldv,
                1.0,
                &mut c[ix(1, k + 1, ldc)..],
                ldc,
            )?;
        }
        dtrmm(b'R', b'L', b'T', b'U', m, k, 1.0, v, ldv, work, ldwork)?;
        for j in 1..=k {
            for i in 1..=m {
                c[ix(i, j, ldc)] = c[ix(i, j, ldc)] - work[ix(i, j, ldwork)];
            }
        }
    }
    Ok(())
}

/// `DLARFB` for `STOREV = 'C'`, `DIRECT = 'B'` (`dlarfb.f:359-471`) and
/// `STOREV = 'R'` (`dlarfb.f:472-707`). A `STOREV` other than `'C'`/`'R'`
/// does nothing, as upstream.
#[allow(
    clippy::many_single_char_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]
fn dlarfb_other(
    side: u8,
    trans: u8,
    transt: u8,
    direct: u8,
    storev: u8,
    m: usize,
    n: usize,
    k: usize,
    v: &[f64],
    ldv: usize,
    t: &[f64],
    ldt: usize,
    c: &mut [f64],
    ldc: usize,
    work: &mut [f64],
    ldwork: usize,
) -> Result<(), LapackError> {
    let left = lsame(side, b'L');
    let right = lsame(side, b'R');
    let fwd = lsame(direct, b'F');
    if lsame(storev, b'C') && !fwd {
        if left {
            // dlarfb.f:365-417: W := C2**T (rows M-K+1..M of C).
            for j in 1..=k {
                dcopy(n, &c[ix(m - k + j, 1, ldc)..], ldc, &mut work[ix(1, j, ldwork)..], 1);
            }
            dtrmm(b'R', b'U', b'N', b'U', n, k, 1.0, &v[ix(m - k + 1, 1, ldv)..], ldv, work, ldwork)?;
            if m > k {
                dgemm(b'T', b'N', n, k, m - k, 1.0, c, ldc, v, ldv, 1.0, work, ldwork)?;
            }
            dtrmm(b'R', b'L', transt, b'N', n, k, 1.0, t, ldt, work, ldwork)?;
            if m > k {
                dgemm(b'N', b'T', m - k, n, k, -1.0, v, ldv, work, ldwork, 1.0, c, ldc)?;
            }
            dtrmm(b'R', b'U', b'T', b'U', n, k, 1.0, &v[ix(m - k + 1, 1, ldv)..], ldv, work, ldwork)?;
            for j in 1..=k {
                for i in 1..=n {
                    let p = ix(m - k + j, i, ldc);
                    c[p] = c[p] - work[ix(i, j, ldwork)];
                }
            }
        } else if right {
            // dlarfb.f:418-470: W := C2 (columns N-K+1..N of C).
            for j in 1..=k {
                dcopy(m, &c[ix(1, n - k + j, ldc)..], 1, &mut work[ix(1, j, ldwork)..], 1);
            }
            dtrmm(b'R', b'U', b'N', b'U', m, k, 1.0, &v[ix(n - k + 1, 1, ldv)..], ldv, work, ldwork)?;
            if n > k {
                dgemm(b'N', b'N', m, k, n - k, 1.0, c, ldc, v, ldv, 1.0, work, ldwork)?;
            }
            dtrmm(b'R', b'L', trans, b'N', m, k, 1.0, t, ldt, work, ldwork)?;
            if n > k {
                dgemm(b'N', b'T', m, n - k, k, -1.0, work, ldwork, v, ldv, 1.0, c, ldc)?;
            }
            dtrmm(b'R', b'U', b'T', b'U', m, k, 1.0, &v[ix(n - k + 1, 1, ldv)..], ldv, work, ldwork)?;
            for j in 1..=k {
                for i in 1..=m {
                    let p = ix(i, n - k + j, ldc);
                    c[p] = c[p] - work[ix(i, j, ldwork)];
                }
            }
        }
    } else if lsame(storev, b'R') && fwd {
        if left {
            // dlarfb.f:479-533
            for j in 1..=k {
                dcopy(n, &c[ix(j, 1, ldc)..], ldc, &mut work[ix(1, j, ldwork)..], 1);
            }
            dtrmm(b'R', b'U', b'T', b'U', n, k, 1.0, v, ldv, work, ldwork)?;
            if m > k {
                dgemm(b'T', b'T', n, k, m - k, 1.0, &c[ix(k + 1, 1, ldc)..], ldc, &v[ix(1, k + 1, ldv)..], ldv, 1.0, work, ldwork)?;
            }
            dtrmm(b'R', b'U', transt, b'N', n, k, 1.0, t, ldt, work, ldwork)?;
            if m > k {
                dgemm(b'T', b'T', m - k, n, k, -1.0, &v[ix(1, k + 1, ldv)..], ldv, work, ldwork, 1.0, &mut c[ix(k + 1, 1, ldc)..], ldc)?;
            }
            dtrmm(b'R', b'U', b'N', b'U', n, k, 1.0, v, ldv, work, ldwork)?;
            for j in 1..=k {
                for i in 1..=n {
                    let p = ix(j, i, ldc);
                    c[p] = c[p] - work[ix(i, j, ldwork)];
                }
            }
        } else if right {
            // dlarfb.f:534-589
            for j in 1..=k {
                dcopy(m, &c[ix(1, j, ldc)..], 1, &mut work[ix(1, j, ldwork)..], 1);
            }
            dtrmm(b'R', b'U', b'T', b'U', m, k, 1.0, v, ldv, work, ldwork)?;
            if n > k {
                dgemm(b'N', b'T', m, k, n - k, 1.0, &c[ix(1, k + 1, ldc)..], ldc, &v[ix(1, k + 1, ldv)..], ldv, 1.0, work, ldwork)?;
            }
            dtrmm(b'R', b'U', trans, b'N', m, k, 1.0, t, ldt, work, ldwork)?;
            if n > k {
                dgemm(b'N', b'N', m, n - k, k, -1.0, work, ldwork, &v[ix(1, k + 1, ldv)..], ldv, 1.0, &mut c[ix(1, k + 1, ldc)..], ldc)?;
            }
            dtrmm(b'R', b'U', b'N', b'U', m, k, 1.0, v, ldv, work, ldwork)?;
            for j in 1..=k {
                for i in 1..=m {
                    let p = ix(i, j, ldc);
                    c[p] = c[p] - work[ix(i, j, ldwork)];
                }
            }
        }
    } else if lsame(storev, b'R') {
        if left {
            // dlarfb.f:595-647
            for j in 1..=k {
                dcopy(n, &c[ix(m - k + j, 1, ldc)..], ldc, &mut work[ix(1, j, ldwork)..], 1);
            }
            dtrmm(b'R', b'L', b'T', b'U', n, k, 1.0, &v[ix(1, m - k + 1, ldv)..], ldv, work, ldwork)?;
            if m > k {
                dgemm(b'T', b'T', n, k, m - k, 1.0, c, ldc, v, ldv, 1.0, work, ldwork)?;
            }
            dtrmm(b'R', b'L', transt, b'N', n, k, 1.0, t, ldt, work, ldwork)?;
            if m > k {
                dgemm(b'T', b'T', m - k, n, k, -1.0, v, ldv, work, ldwork, 1.0, c, ldc)?;
            }
            dtrmm(b'R', b'L', b'N', b'U', n, k, 1.0, &v[ix(1, m - k + 1, ldv)..], ldv, work, ldwork)?;
            for j in 1..=k {
                for i in 1..=n {
                    let p = ix(m - k + j, i, ldc);
                    c[p] = c[p] - work[ix(i, j, ldwork)];
                }
            }
        } else if right {
            // dlarfb.f:648-701
            for j in 1..=k {
                dcopy(m, &c[ix(1, n - k + j, ldc)..], 1, &mut work[ix(1, j, ldwork)..], 1);
            }
            dtrmm(b'R', b'L', b'T', b'U', m, k, 1.0, &v[ix(1, n - k + 1, ldv)..], ldv, work, ldwork)?;
            if n > k {
                dgemm(b'N', b'T', m, k, n - k, 1.0, c, ldc, v, ldv, 1.0, work, ldwork)?;
            }
            dtrmm(b'R', b'L', trans, b'N', m, k, 1.0, t, ldt, work, ldwork)?;
            if n > k {
                dgemm(b'N', b'N', m, n - k, k, -1.0, work, ldwork, v, ldv, 1.0, c, ldc)?;
            }
            dtrmm(b'R', b'L', b'N', b'U', m, k, 1.0, &v[ix(1, n - k + 1, ldv)..], ldv, work, ldwork)?;
            for j in 1..=k {
                for i in 1..=m {
                    let p = ix(i, n - k + j, ldc);
                    c[p] = c[p] - work[ix(i, j, ldwork)];
                }
            }
        }
    }
    Ok(())
}
