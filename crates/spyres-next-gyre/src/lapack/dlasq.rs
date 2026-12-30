// SPDX-License-Identifier: GPL-3.0-only
//! Reference LAPACK 3.12.0 dqds singular-value routines (`SRC/dlasq1.f` to
//! `SRC/dlasq6.f`) and the sort `SRC/dlasrt.f`, double precision, as the
//! MESA SDK `26.6.1` builds them (`gfortran -O2 -fPIC`).
//!
//! `DLASQ1` is the no-vector path of `ZBDSQR` and `DBDSQR`
//! (`zbdsqr.f:328-335`). The qd array `Z` is 1-based in the Fortran and
//! indexed with signed arithmetic (`N0` may fall below `I0`), so the
//! routines here keep `isize` indices and address `Z(k)` as `z[k - 1]`.
//!
//! `IEEE` is `ILAENV(10, 'DLASQ2', ...)` (`SRC/ilaenv.f:718-726`), which is
//! `IEEECK(1, 0.0, 1.0)` (`SRC/ieeeck.f`): `1` on IEEE-754 hardware, so
//! [`dlasq2`] runs the `IEEE = .TRUE.` branches of [`dlasq5`]. Both
//! branches are transcribed.
//!
//! Fortran `MAX`/`MIN` are gfortran's `MAX_EXPR`/`MIN_EXPR`
//! ([`fmax`]/[`fmin`] with the source's operand order); several arguments
//! fold left to right.

// Upstream's statement forms are kept (nested IFs, the explicit swap
// through a temporary, `DESIG = SIGMA - (T - TAU) + DESIG`).
#![allow(
    clippy::collapsible_if,
    clippy::manual_swap,
    clippy::assign_op_pattern
)]

use super::aux::{dlas2, fmax, fmin};
use super::blas::dcopy;
use super::eig::dlascl_g;
use super::{dlamch, lsame, LapackError};

fn bad(routine: &'static str, info: i32) -> LapackError {
    LapackError::IllegalArgument { routine, info }
}

/// `Z(k)` of the 1-based Fortran array.
#[inline]
#[allow(clippy::cast_sign_loss)]
fn at(k: isize) -> usize {
    debug_assert!(k >= 1);
    (k - 1) as usize
}

/// `DLASRT` (`SRC/dlasrt.f`): sort `d(1:n)` increasing (`id = 'I'`) or
/// decreasing (`'D'`) by quicksort with insertion sort below 20 entries.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] for an invalid `id`.
pub fn dlasrt(id: u8, n: usize, d: &mut [f64]) -> Result<(), LapackError> {
    const SELECT: isize = 20;
    let dir = if lsame(id, b'D') {
        0
    } else if lsame(id, b'I') {
        1
    } else {
        return Err(bad("DLASRT", -1));
    };
    if n <= 1 {
        return Ok(());
    }
    // The 1-based D(k) is d[at(k)]; START/ENDD are signed because a
    // pushed segment J+1..ENDD may be empty.
    let mut stack = [[0_isize; 2]; 32];
    let mut stkpnt = 1;
    stack[0] = [1, n as isize];
    // label 10 (dlasrt.f:150-295)
    while stkpnt > 0 {
        let start = stack[stkpnt - 1][0];
        let endd = stack[stkpnt - 1][1];
        stkpnt -= 1;
        if endd - start <= SELECT && endd - start > 0 {
            // Insertion sort (dlasrt.f:158-190)
            for i in start + 1..=endd {
                for j in (start + 1..=i).rev() {
                    let swap = if dir == 0 {
                        d[at(j)] > d[at(j - 1)]
                    } else {
                        d[at(j)] < d[at(j - 1)]
                    };
                    if swap {
                        d.swap(at(j), at(j - 1));
                    } else {
                        break;
                    }
                }
            }
        } else if endd - start > SELECT {
            // Median of three (dlasrt.f:198-218)
            let d1 = d[at(start)];
            let d2 = d[at(endd)];
            let i = (start + endd) / 2;
            let d3 = d[at(i)];
            let dmnmx = if d1 < d2 {
                if d3 < d1 {
                    d1
                } else if d3 < d2 {
                    d3
                } else {
                    d2
                }
            } else if d3 < d2 {
                d2
            } else if d3 < d1 {
                d3
            } else {
                d1
            };
            // Partition (dlasrt.f:220-292)
            let mut i = start - 1;
            let mut j = endd + 1;
            loop {
                loop {
                    j -= 1;
                    let cont = if dir == 0 {
                        d[at(j)] < dmnmx
                    } else {
                        d[at(j)] > dmnmx
                    };
                    if !cont {
                        break;
                    }
                }
                loop {
                    i += 1;
                    let cont = if dir == 0 {
                        d[at(i)] > dmnmx
                    } else {
                        d[at(i)] < dmnmx
                    };
                    if !cont {
                        break;
                    }
                }
                if i < j {
                    d.swap(at(i), at(j));
                } else {
                    break;
                }
            }
            if j - start > endd - j - 1 {
                stkpnt += 1;
                stack[stkpnt - 1] = [start, j];
                stkpnt += 1;
                stack[stkpnt - 1] = [j + 1, endd];
            } else {
                stkpnt += 1;
                stack[stkpnt - 1] = [j + 1, endd];
                stkpnt += 1;
                stack[stkpnt - 1] = [start, j];
            }
        }
    }
    Ok(())
}

/// `DLASQ1` (`SRC/dlasq1.f`): singular values of the `n x n` bidiagonal
/// matrix with diagonal `d` and off-diagonal `e(1:n-1)`, by dqds. On exit
/// `d` holds them in decreasing order. `work` needs `4*n` entries. Returns
/// `INFO`: `0`, or `1`, `2`, `3` as `DLASQ2` (with `INFO = 2` the
/// partially converged `d` and `e(1:n)` are returned, so `e` then needs
/// `n` entries, as `DLASQ1` declares).
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] when `INFO = 2` must write `E(N)` but
/// `e` has fewer than `n` entries; propagates `DLASCL`/`DLASQ2` errors.
pub fn dlasq1(
    n: usize,
    d: &mut [f64],
    e: &mut [f64],
    work: &mut [f64],
) -> Result<i32, LapackError> {
    // dlasq1.f:142-157
    if n == 0 {
        return Ok(0);
    } else if n == 1 {
        d[0] = d[0].abs();
        return Ok(0);
    } else if n == 2 {
        let (sigmn, sigmx) = dlas2(d[0], e[0], d[1]);
        d[0] = sigmx;
        d[1] = sigmn;
        return Ok(0);
    }
    // Estimate the largest singular value (dlasq1.f:161-166)
    let mut sigmx = 0.0_f64;
    for i in 1..n {
        d[i - 1] = d[i - 1].abs();
        sigmx = fmax(sigmx, e[i - 1].abs());
    }
    d[n - 1] = d[n - 1].abs();
    // Early return if SIGMX is zero (matrix is already diagonal)
    if sigmx == 0.0 {
        dlasrt(b'D', n, d)?;
        return Ok(0);
    }
    for &di in d.iter().take(n) {
        sigmx = fmax(sigmx, di);
    }
    // Copy D and E into WORK (in the Z format) and scale (dlasq1.f:182-195)
    let eps = dlamch::PREC;
    let safmin = dlamch::SFMIN;
    let scale = (eps / safmin).sqrt();
    dcopy(n, d, 1, work, 2);
    dcopy(n - 1, e, 1, &mut work[1..], 2);
    dlascl_g(sigmx, scale, 2 * n - 1, 1, work, 2 * n - 1)?;
    for w in work.iter_mut().take(2 * n - 1) {
        *w = *w * *w;
    }
    work[2 * n - 1] = 0.0;
    let info = dlasq2(n, work)?;
    if info == 0 {
        // dlasq1.f:199-203
        for i in 1..=n {
            d[i - 1] = work[i - 1].sqrt();
        }
        dlascl_g(scale, sigmx, n, 1, d, n)?;
    } else if info == 2 {
        // dlasq1.f:204-214: E(N) is written although ZBDSQR/DBDSQR declare
        // E(N-1)
        if e.len() < n {
            return Err(bad("DLASQ1", -3));
        }
        for i in 1..=n {
            d[i - 1] = work[2 * i - 2].sqrt();
            e[i - 1] = work[2 * i - 1].sqrt();
        }
        dlascl_g(scale, sigmx, n, 1, d, n)?;
        dlascl_g(scale, sigmx, n, 1, e, n)?;
    }
    Ok(info)
}

/// `DLASQ2` (`SRC/dlasq2.f`): eigenvalues of the positive definite
/// tridiagonal matrix of the qd array `z` (`4*n` entries: `q(1:n)` and
/// `e(1:n-1)` interleaved on entry) by dqds. On exit `Z(1:n)` holds the
/// eigenvalues in decreasing order and `Z(2n+1:2n+5)` the trace, their sum,
/// `ITER`, `NDIV/N**2` and `100*NFAIL/ITER`. Returns `INFO` (`0`; `1`, `2`
/// or `3` on failure; a negative `-(200+k)` when `Z(k) < 0`, after
/// `XERBLA`, as upstream).
///
/// # Errors
///
/// Propagates [`dlasrt`] errors (none for the `'D'` sorts used here).
// Upstream computes EMIN and QMAX values it never reads (dlasq2.f:222-251,
// 393-410); they are kept to follow the source.
#[allow(
    unused_assignments,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::many_single_char_names
)]
pub fn dlasq2(n: usize, z: &mut [f64]) -> Result<i32, LapackError> {
    const CBIAS: f64 = 1.50;
    const HALF: f64 = 0.5;
    const ONE: f64 = 1.0;
    const TWO: f64 = 2.0;
    const FOUR: f64 = 4.0;
    const HUNDRD: f64 = 100.0;
    let mut info = 0;
    let eps = dlamch::PREC;
    let safmin = dlamch::SFMIN;
    let tol = eps * HUNDRD;
    let tol2 = tol * tol;
    let ni = n as isize;
    if n == 0 {
        return Ok(0);
    } else if n == 1 {
        // 1-by-1 case (dlasq2.f:171-179)
        if z[0] < 0.0 {
            info = -201;
        }
        return Ok(info);
    } else if n == 2 {
        // 2-by-2 case (dlasq2.f:180-216)
        if z[0] < 0.0 {
            return Ok(-201);
        } else if z[1] < 0.0 {
            return Ok(-202);
        } else if z[2] < 0.0 {
            return Ok(-203);
        } else if z[2] > z[0] {
            let d = z[2];
            z[2] = z[0];
            z[0] = d;
        }
        z[4] = z[0] + z[1] + z[2];
        if z[1] > z[2] * tol2 {
            let mut t = HALF * ((z[0] - z[2]) + z[1]);
            let mut s = z[2] * (z[1] / t);
            if s <= t {
                s = z[2] * (z[1] / (t * (ONE + (ONE + s / t).sqrt())));
            } else {
                s = z[2] * (z[1] / (t + t.sqrt() * (t + s).sqrt()));
            }
            t = z[0] + (s + z[1]);
            z[2] *= z[0] / t;
            z[0] = t;
        }
        z[1] = z[2];
        z[5] = z[1] + z[0];
        return Ok(0);
    }
    // Check for negative data and compute sums of q's and e's
    // (dlasq2.f:221-251)
    z[2 * n - 1] = 0.0;
    let mut emin = z[1];
    let mut qmax = 0.0_f64;
    let mut d = 0.0_f64;
    let mut e = 0.0_f64;
    let mut k = 1;
    while k <= 2 * (n - 1) {
        if z[k - 1] < 0.0 {
            return Ok(-(200 + k as i32));
        } else if z[k] < 0.0 {
            return Ok(-(200 + k as i32 + 1));
        }
        d += z[k - 1];
        e += z[k];
        qmax = fmax(qmax, z[k - 1]);
        emin = fmin(emin, z[k]);
        // ZMAX = MAX(QMAX, ZMAX, Z(K+1)) (dlasq2.f:242) is never read
        k += 2;
    }
    if z[2 * n - 2] < 0.0 {
        return Ok(-(200 + 2 * n as i32 - 1));
    }
    d += z[2 * n - 2];
    qmax = fmax(qmax, z[2 * n - 2]);
    // Check for diagonality (dlasq2.f:255-262)
    if e == 0.0 {
        for k in 2..=n {
            z[k - 1] = z[2 * k - 2];
        }
        dlasrt(b'D', n, z)?;
        z[2 * n - 2] = d;
        return Ok(0);
    }
    let trace = d + e;
    // Check for zero data (dlasq2.f:268-271)
    if trace == 0.0 {
        z[2 * n - 2] = 0.0;
        return Ok(0);
    }
    // ILAENV(10, 'DLASQ2', ...) = IEEECK(1, 0.0, 1.0) = 1 (module docs)
    let ieee = true;
    // Rearrange data for locality: Z = (q1, qq1, e1, ee1, q2, ...)
    // (dlasq2.f:279-284)
    let mut k = 2 * ni;
    while k >= 2 {
        z[at(2 * k)] = 0.0;
        z[at(2 * k - 1)] = z[at(k)];
        z[at(2 * k - 2)] = 0.0;
        z[at(2 * k - 3)] = z[at(k - 1)];
        k -= 2;
    }
    let mut i0: isize = 1;
    let mut n0: isize = ni;
    // Reverse the qd-array, if warranted (dlasq2.f:291-301)
    if CBIAS * z[at(4 * i0 - 3)] < z[at(4 * n0 - 3)] {
        let ipn4 = 4 * (i0 + n0);
        let mut i4 = 4 * i0;
        while i4 <= 2 * (i0 + n0 - 1) {
            z.swap(at(i4 - 3), at(ipn4 - i4 - 3));
            z.swap(at(i4 - 1), at(ipn4 - i4 - 5));
            i4 += 4;
        }
    }
    // Initial split checking via dqd and Li's test (dlasq2.f:305-353)
    let mut pp: isize = 0;
    for _k in 1..=2 {
        d = z[at(4 * n0 + pp - 3)];
        let mut i4 = 4 * (n0 - 1) + pp;
        while i4 >= 4 * i0 + pp {
            if z[at(i4 - 1)] <= tol2 * d {
                z[at(i4 - 1)] = -0.0;
                d = z[at(i4 - 3)];
            } else {
                d = z[at(i4 - 3)] * (d / (d + z[at(i4 - 1)]));
            }
            i4 -= 4;
        }
        // dqd maps Z to ZZ plus Li's test
        emin = z[at(4 * i0 + pp + 1)];
        d = z[at(4 * i0 + pp - 3)];
        let mut i4 = 4 * i0 + pp;
        while i4 <= 4 * (n0 - 1) + pp {
            z[at(i4 - 2 * pp - 2)] = d + z[at(i4 - 1)];
            if z[at(i4 - 1)] <= tol2 * d {
                z[at(i4 - 1)] = -0.0;
                z[at(i4 - 2 * pp - 2)] = d;
                z[at(i4 - 2 * pp)] = 0.0;
                d = z[at(i4 + 1)];
            } else if safmin * z[at(i4 + 1)] < z[at(i4 - 2 * pp - 2)]
                && safmin * z[at(i4 - 2 * pp - 2)] < z[at(i4 + 1)]
            {
                let temp = z[at(i4 + 1)] / z[at(i4 - 2 * pp - 2)];
                z[at(i4 - 2 * pp)] = z[at(i4 - 1)] * temp;
                d *= temp;
            } else {
                z[at(i4 - 2 * pp)] =
                    z[at(i4 + 1)] * (z[at(i4 - 1)] / z[at(i4 - 2 * pp - 2)]);
                d = z[at(i4 + 1)] * (d / z[at(i4 - 2 * pp - 2)]);
            }
            emin = fmin(emin, z[at(i4 - 2 * pp)]);
            i4 += 4;
        }
        z[at(4 * n0 - pp - 2)] = d;
        // Now find qmax
        qmax = z[at(4 * i0 - pp - 2)];
        let mut i4 = 4 * i0 - pp + 2;
        while i4 <= 4 * n0 - pp - 2 {
            qmax = fmax(qmax, z[at(i4)]);
            i4 += 4;
        }
        // Prepare for the next iteration on K
        pp = 1 - pp;
    }
    // Initialise variables to pass to DLASQ3 (dlasq2.f:357-368)
    let mut st = Dlasq3State {
        ttype: 0,
        dmin1: 0.0,
        dmin2: 0.0,
        dn: 0.0,
        dn1: 0.0,
        dn2: 0.0,
        g: 0.0,
        tau: 0.0,
        iter: 2,
        nfail: 0,
        ndiv: 2 * (n0 - i0),
        dmin: 0.0,
        sigma: 0.0,
        desig: 0.0,
        qmax,
    };
    let mut converged = false;
    'l160: for _iwhila in 1..=n + 1 {
        if n0 < 1 {
            converged = true;
            break 'l160;
        }
        // While array unfinished do: E(N0) holds the value of SIGMA when
        // submatrix in I0:N0 splits from the rest of the array, but is
        // negated (dlasq2.f:379-388)
        st.desig = 0.0;
        if n0 == ni {
            st.sigma = 0.0;
        } else {
            st.sigma = -z[at(4 * n0 - 1)];
        }
        if st.sigma < 0.0 {
            return Ok(1);
        }
        // Find last unreduced submatrix's top index I0, find QMAX and EMIN.
        // Find Gershgorin-type bound if Q's much greater than E's
        // (dlasq2.f:393-414)
        let mut emax = 0.0_f64;
        if n0 > i0 {
            emin = z[at(4 * n0 - 5)].abs();
        } else {
            emin = 0.0;
        }
        let mut qmin = z[at(4 * n0 - 3)];
        qmax = qmin;
        let mut i4 = 4 * n0;
        let mut found = false;
        while i4 >= 8 {
            if z[at(i4 - 5)] <= 0.0 {
                found = true;
                break;
            }
            if qmin >= FOUR * emax {
                qmin = fmin(qmin, z[at(i4 - 3)]);
                emax = fmax(emax, z[at(i4 - 5)]);
            }
            qmax = fmax(qmax, z[at(i4 - 7)] + z[at(i4 - 5)]);
            emin = fmin(emin, z[at(i4 - 5)]);
            i4 -= 4;
        }
        if !found {
            i4 = 4;
        }
        // label 100
        i0 = i4 / 4;
        pp = 0;
        // dlasq2.f:417-447
        if n0 - i0 > 1 {
            let mut dee = z[at(4 * i0 - 3)];
            let mut deemin = dee;
            let mut kmin = i0;
            let mut i4 = 4 * i0 + 1;
            while i4 <= 4 * n0 - 3 {
                dee = z[at(i4)] * (dee / (dee + z[at(i4 - 2)]));
                if dee <= deemin {
                    deemin = dee;
                    kmin = (i4 + 3) / 4;
                }
                i4 += 4;
            }
            if (kmin - i0) * 2 < n0 - kmin && deemin <= HALF * z[at(4 * n0 - 3)]
            {
                let ipn4 = 4 * (i0 + n0);
                pp = 2;
                let mut i4 = 4 * i0;
                while i4 <= 2 * (i0 + n0 - 1) {
                    z.swap(at(i4 - 3), at(ipn4 - i4 - 3));
                    z.swap(at(i4 - 2), at(ipn4 - i4 - 2));
                    z.swap(at(i4 - 1), at(ipn4 - i4 - 5));
                    z.swap(at(i4), at(ipn4 - i4 - 4));
                    i4 += 4;
                }
            }
        }
        // Put -(initial shift) into DMIN (dlasq2.f:451)
        st.dmin = -fmax(0.0, qmin - TWO * qmin.sqrt() * emax.sqrt());
        // Now I0:N0 is unreduced. PP = 0 for ping, PP = 1 for pong. PP = 2
        // indicates that flipping was applied to the Z array and that the
        // tests for deflation upon entry in DLASQ3 should not be performed
        // (dlasq2.f:459-501)
        st.qmax = qmax;
        let nbig = 100 * (n0 - i0 + 1);
        let mut done = false;
        for _iwhilb in 1..=nbig {
            if i0 > n0 {
                done = true;
                break;
            }
            // While submatrix unfinished take a good dqds step
            dlasq3(i0, &mut n0, z, &mut pp, ieee, &mut st);
            pp = 1 - pp;
            // When EMIN is very small check for splits
            if pp == 0 && n0 - i0 >= 3 {
                if z[at(4 * n0)] <= tol2 * st.qmax
                    || z[at(4 * n0 - 1)] <= tol2 * st.sigma
                {
                    let mut splt = i0 - 1;
                    st.qmax = z[at(4 * i0 - 3)];
                    emin = z[at(4 * i0 - 1)];
                    let mut oldemn = z[at(4 * i0)];
                    let mut i4 = 4 * i0;
                    while i4 <= 4 * (n0 - 3) {
                        if z[at(i4)] <= tol2 * z[at(i4 - 3)]
                            || z[at(i4 - 1)] <= tol2 * st.sigma
                        {
                            z[at(i4 - 1)] = -st.sigma;
                            splt = i4 / 4;
                            st.qmax = 0.0;
                            emin = z[at(i4 + 3)];
                            oldemn = z[at(i4 + 4)];
                        } else {
                            st.qmax = fmax(st.qmax, z[at(i4 + 1)]);
                            emin = fmin(emin, z[at(i4 - 1)]);
                            oldemn = fmin(oldemn, z[at(i4)]);
                        }
                        i4 += 4;
                    }
                    z[at(4 * n0 - 1)] = emin;
                    z[at(4 * n0)] = oldemn;
                    i0 = splt + 1;
                }
            }
        }
        if done {
            // label 150
            continue 'l160;
        }
        // Maximum number of iterations exceeded, restore the shift SIGMA
        // and place the new d's and e's in a qd array. This might need to
        // be done for several blocks (dlasq2.f:503-545)
        info = 2;
        let mut i1 = i0;
        let mut n1;
        loop {
            // label 145
            let mut tempq = z[at(4 * i0 - 3)];
            z[at(4 * i0 - 3)] += st.sigma;
            for k in i0 + 1..=n0 {
                let tempe = z[at(4 * k - 5)];
                z[at(4 * k - 5)] *= tempq / z[at(4 * k - 7)];
                tempq = z[at(4 * k - 3)];
                z[at(4 * k - 3)] =
                    z[at(4 * k - 3)] + st.sigma + tempe - z[at(4 * k - 5)];
            }
            // Prepare to do this on the previous block if there is one
            if i1 > 1 {
                n1 = i1 - 1;
                while i1 >= 2 && z[at(4 * i1 - 5)] >= 0.0 {
                    i1 -= 1;
                }
                st.sigma = -z[at(4 * n1 - 1)];
            } else {
                break;
            }
        }
        for k in 1..=ni {
            z[at(2 * k - 1)] = z[at(4 * k - 3)];
            // Only the block 1..N0 is unfinished. The rest of the e's must
            // be essentially zero, although sometimes other data has been
            // stored in them.
            if k < n0 {
                z[at(2 * k)] = z[at(4 * k - 1)];
            } else {
                z[at(2 * k)] = 0.0;
            }
        }
        return Ok(info);
    }
    if !converged {
        // dlasq2.f:553-554
        return Ok(3);
    }
    // label 170: move q's to the front (dlasq2.f:562-564)
    for k in 2..=n {
        z[k - 1] = z[4 * k - 4];
    }
    // Sort and compute sum of eigenvalues (dlasq2.f:568-573)
    dlasrt(b'D', n, z)?;
    e = 0.0;
    for k in (1..=n).rev() {
        e += z[k - 1];
    }
    // Store trace, sum(eigenvalues) and information on performance
    // (dlasq2.f:577-581)
    z[2 * n] = trace;
    z[2 * n + 1] = e;
    z[2 * n + 2] = st.iter as f64;
    z[2 * n + 3] = st.ndiv as f64 / (n * n) as f64;
    z[2 * n + 4] = HUNDRD * st.nfail as f64 / st.iter as f64;
    Ok(info)
}

/// The scalar arguments `DLASQ2` threads through `DLASQ3`
/// (`DMIN, SIGMA, DESIG, QMAX, NFAIL, ITER, NDIV, TTYPE, DMIN1, DMIN2, DN,
/// DN1, DN2, G, TAU`; `SRC/dlasq3.f:179-181`), all in/out.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dlasq3State {
    /// `DMIN`: minimum value of `d`.
    pub dmin: f64,
    /// `SIGMA`: sum of shifts used in the current segment.
    pub sigma: f64,
    /// `DESIG`: lower order part of `SIGMA`.
    pub desig: f64,
    /// `QMAX`: maximum value of `q`.
    pub qmax: f64,
    /// `NFAIL`: count of times the shift was too big.
    pub nfail: isize,
    /// `ITER`: count of iterations.
    pub iter: isize,
    /// `NDIV`: count of divisions.
    pub ndiv: isize,
    /// `TTYPE`: shift type.
    pub ttype: i32,
    /// `DMIN1`: minimum value of `d`, excluding `D(N0)`.
    pub dmin1: f64,
    /// `DMIN2`: minimum value of `d`, excluding `D(N0)` and `D(N0-1)`.
    pub dmin2: f64,
    /// `DN`: `d(N0)`.
    pub dn: f64,
    /// `DN1`: `d(N0-1)`.
    pub dn1: f64,
    /// `DN2`: `d(N0-2)`.
    pub dn2: f64,
    /// `G`: damping parameter of [`dlasq4`].
    pub g: f64,
    /// `TAU`: the shift.
    pub tau: f64,
}

/// `DLASQ3` (`SRC/dlasq3.f`): check for deflation, compute a shift
/// ([`dlasq4`]) and take one dqds transform ([`dlasq5`], or [`dlasq6`]
/// with zero shift). `i0`, `n0` and `pp` are `I0`, `N0` (in/out) and `PP`
/// (in/out: `0` ping, `1` pong, `2` after a flip); `z` holds `4*n`
/// entries.
#[allow(clippy::many_single_char_names)]
pub fn dlasq3(
    i0: isize,
    n0: &mut isize,
    z: &mut [f64],
    pp: &mut isize,
    ieee: bool,
    st: &mut Dlasq3State,
) {
    const CBIAS: f64 = 1.50;
    const QURTR: f64 = 0.250;
    const HALF: f64 = 0.5;
    const ONE: f64 = 1.0;
    const TWO: f64 = 2.0;
    const HUNDRD: f64 = 100.0;
    let n0in = *n0;
    let eps = dlamch::PREC;
    let tol = eps * HUNDRD;
    let tol2 = tol * tol;
    // Check for deflation (label 10, dlasq3.f:230-283)
    loop {
        if *n0 < i0 {
            return;
        }
        let nn = 4 * *n0 + *pp;
        let mut two_by_two = false;
        if *n0 != i0 {
            if *n0 == i0 + 1 {
                two_by_two = true;
            } else if z[at(nn - 5)] > tol2 * (st.sigma + z[at(nn - 3)])
                && z[at(nn - 2 * *pp - 4)] > tol2 * z[at(nn - 7)]
            {
                // label 30
                if z[at(nn - 9)] > tol2 * st.sigma
                    && z[at(nn - 2 * *pp - 8)] > tol2 * z[at(nn - 11)]
                {
                    break; // label 50
                }
                two_by_two = true;
            }
        }
        if two_by_two {
            // label 40
            if z[at(nn - 3)] > z[at(nn - 7)] {
                z.swap(at(nn - 3), at(nn - 7));
            }
            let mut t =
                HALF * ((z[at(nn - 7)] - z[at(nn - 3)]) + z[at(nn - 5)]);
            if z[at(nn - 5)] > z[at(nn - 3)] * tol2 && t != 0.0 {
                let mut s = z[at(nn - 3)] * (z[at(nn - 5)] / t);
                if s <= t {
                    s = z[at(nn - 3)]
                        * (z[at(nn - 5)] / (t * (ONE + (ONE + s / t).sqrt())));
                } else {
                    s = z[at(nn - 3)]
                        * (z[at(nn - 5)] / (t + t.sqrt() * (t + s).sqrt()));
                }
                t = z[at(nn - 7)] + (s + z[at(nn - 5)]);
                z[at(nn - 3)] *= z[at(nn - 7)] / t;
                z[at(nn - 7)] = t;
            }
            z[at(4 * *n0 - 7)] = z[at(nn - 7)] + st.sigma;
            z[at(4 * *n0 - 3)] = z[at(nn - 3)] + st.sigma;
            *n0 -= 2;
        } else {
            // label 20
            z[at(4 * *n0 - 3)] = z[at(4 * *n0 + *pp - 3)] + st.sigma;
            *n0 -= 1;
        }
    }
    // label 50 (dlasq3.f:285-320)
    if *pp == 2 {
        *pp = 0;
    }
    let (n0v, ppv) = (*n0, *pp);
    // Reverse the qd-array, if warranted
    if st.dmin <= 0.0 || n0v < n0in {
        if CBIAS * z[at(4 * i0 + ppv - 3)] < z[at(4 * n0v + ppv - 3)] {
            let ipn4 = 4 * (i0 + n0v);
            let mut j4 = 4 * i0;
            while j4 <= 2 * (i0 + n0v - 1) {
                z.swap(at(j4 - 3), at(ipn4 - j4 - 3));
                z.swap(at(j4 - 2), at(ipn4 - j4 - 2));
                z.swap(at(j4 - 1), at(ipn4 - j4 - 5));
                z.swap(at(j4), at(ipn4 - j4 - 4));
                j4 += 4;
            }
            if n0v - i0 <= 4 {
                z[at(4 * n0v + ppv - 1)] = z[at(4 * i0 + ppv - 1)];
                z[at(4 * n0v - ppv)] = z[at(4 * i0 - ppv)];
            }
            st.dmin2 = fmin(st.dmin2, z[at(4 * n0v + ppv - 1)]);
            z[at(4 * n0v + ppv - 1)] = fmin(
                fmin(z[at(4 * n0v + ppv - 1)], z[at(4 * i0 + ppv - 1)]),
                z[at(4 * i0 + ppv + 3)],
            );
            z[at(4 * n0v - ppv)] = fmin(
                fmin(z[at(4 * n0v - ppv)], z[at(4 * i0 - ppv)]),
                z[at(4 * i0 - ppv + 4)],
            );
            st.qmax = fmax(
                fmax(st.qmax, z[at(4 * i0 + ppv - 3)]),
                z[at(4 * i0 + ppv + 1)],
            );
            st.dmin = -0.0;
        }
    }
    // Choose a shift (dlasq3.f:324-325)
    dlasq4(
        i0,
        n0v,
        z,
        ppv,
        n0in,
        st.dmin,
        st.dmin1,
        st.dmin2,
        st.dn,
        st.dn1,
        st.dn2,
        &mut st.tau,
        &mut st.ttype,
        &mut st.g,
    );
    // Call dqds until DMIN > 0 (label 70, dlasq3.f:329-393)
    let zero_shift;
    loop {
        dlasq5(
            i0,
            n0v,
            z,
            ppv,
            &mut st.tau,
            st.sigma,
            &mut st.dmin,
            &mut st.dmin1,
            &mut st.dmin2,
            &mut st.dn,
            &mut st.dn1,
            &mut st.dn2,
            ieee,
            eps,
        );
        st.ndiv += n0v - i0 + 2;
        st.iter += 1;
        // Check status
        if st.dmin >= 0.0 && st.dmin1 >= 0.0 {
            // Success
            zero_shift = false;
            break;
        } else if st.dmin < 0.0
            && st.dmin1 > 0.0
            && z[at(4 * (n0v - 1) - ppv)] < tol * (st.sigma + st.dn1)
            && st.dn.abs() < tol * st.sigma
        {
            // Convergence hidden by negative DN
            z[at(4 * (n0v - 1) - ppv + 2)] = 0.0;
            st.dmin = 0.0;
            zero_shift = false;
            break;
        } else if st.dmin < 0.0 {
            // TAU too big. Select new TAU and try again
            st.nfail += 1;
            if st.ttype < -22 {
                // Failed twice. Play it safe
                st.tau = 0.0;
            } else if st.dmin1 > 0.0 {
                // Late failure. Gives excellent shift
                st.tau = (st.tau + st.dmin) * (ONE - TWO * eps);
                st.ttype -= 11;
            } else {
                // Early failure. Divide by 4
                st.tau *= QURTR;
                st.ttype -= 12;
            }
        } else if st.dmin.is_nan() {
            // NaN
            if st.tau == 0.0 {
                zero_shift = true;
                break;
            }
            st.tau = 0.0;
        } else {
            // Possible underflow. Play it safe
            zero_shift = true;
            break;
        }
    }
    if zero_shift {
        // Risk of underflow (label 80, dlasq3.f:397-401)
        dlasq6(
            i0,
            n0v,
            z,
            ppv,
            &mut st.dmin,
            &mut st.dmin1,
            &mut st.dmin2,
            &mut st.dn,
            &mut st.dn1,
            &mut st.dn2,
        );
        st.ndiv += n0v - i0 + 2;
        st.iter += 1;
        st.tau = 0.0;
    }
    // label 90 (dlasq3.f:403-412)
    let t;
    if st.tau < st.sigma {
        st.desig += st.tau;
        t = st.sigma + st.desig;
        st.desig -= t - st.sigma;
    } else {
        t = st.sigma + st.tau;
        st.desig = st.sigma - (t - st.tau) + st.desig;
    }
    st.sigma = t;
}

/// `DLASQ4` (`SRC/dlasq4.f`): an approximation `TAU` to the smallest
/// eigenvalue using values of `d` from the previous transform. `tau` is
/// left unchanged on upstream's early `RETURN`s; `ttype` and `g` are
/// in/out.
#[allow(clippy::too_many_arguments, clippy::many_single_char_names)]
pub fn dlasq4(
    i0: isize,
    n0: isize,
    z: &[f64],
    pp: isize,
    n0in: isize,
    dmin: f64,
    dmin1: f64,
    dmin2: f64,
    dn: f64,
    dn1: f64,
    dn2: f64,
    tau: &mut f64,
    ttype: &mut i32,
    g: &mut f64,
) {
    const CNST1: f64 = 0.5630;
    const CNST2: f64 = 1.010;
    const CNST3: f64 = 1.050;
    const QURTR: f64 = 0.250;
    const THIRD: f64 = 0.3330;
    const HALF: f64 = 0.50;
    const ONE: f64 = 1.0;
    const TWO: f64 = 2.0;
    const HUNDRD: f64 = 100.0;
    // A negative DMIN forces the shift to take that absolute value
    // (dlasq4.f:187-191)
    if dmin <= 0.0 {
        *tau = -dmin;
        *ttype = -1;
        return;
    }
    let nn = 4 * n0 + pp;
    let mut s;
    if n0in == n0 {
        // No eigenvalues deflated (dlasq4.f:194-325)
        if dmin == dn || dmin == dn1 {
            let b1 = z[at(nn - 3)].sqrt() * z[at(nn - 5)].sqrt();
            let b2 = z[at(nn - 7)].sqrt() * z[at(nn - 9)].sqrt();
            let a2 = z[at(nn - 7)] + z[at(nn - 5)];
            // Cases 2 and 3
            if dmin == dn && dmin1 == dn1 {
                let gap2 = dmin2 - a2 - dmin2 * QURTR;
                let gap1 = if gap2 > 0.0 && gap2 > b2 {
                    a2 - dn - (b2 / gap2) * b2
                } else {
                    a2 - dn - (b1 + b2)
                };
                if gap1 > 0.0 && gap1 > b1 {
                    s = fmax(dn - (b1 / gap1) * b1, HALF * dmin);
                    *ttype = -2;
                } else {
                    s = 0.0;
                    if dn > b1 {
                        s = dn - b1;
                    }
                    if a2 > b1 + b2 {
                        s = fmin(s, a2 - (b1 + b2));
                    }
                    s = fmax(s, THIRD * dmin);
                    *ttype = -3;
                }
            } else {
                // Case 4
                *ttype = -4;
                s = QURTR * dmin;
                let gam;
                let mut a2;
                let mut b2;
                let mut np;
                if dmin == dn {
                    gam = dn;
                    a2 = 0.0;
                    if z[at(nn - 5)] > z[at(nn - 7)] {
                        return;
                    }
                    b2 = z[at(nn - 5)] / z[at(nn - 7)];
                    np = nn - 9;
                } else {
                    np = nn - 2 * pp;
                    gam = dn1;
                    if z[at(np - 4)] > z[at(np - 2)] {
                        return;
                    }
                    a2 = z[at(np - 4)] / z[at(np - 2)];
                    if z[at(nn - 9)] > z[at(nn - 11)] {
                        return;
                    }
                    b2 = z[at(nn - 9)] / z[at(nn - 11)];
                    np = nn - 13;
                }
                // Approximate contribution to norm squared from I < NN-1
                a2 += b2;
                let mut i4 = np;
                while i4 >= 4 * i0 - 1 + pp {
                    if b2 == 0.0 {
                        break;
                    }
                    let b1 = b2;
                    if z[at(i4)] > z[at(i4 - 2)] {
                        return;
                    }
                    b2 *= z[at(i4)] / z[at(i4 - 2)];
                    a2 += b2;
                    if HUNDRD * fmax(b2, b1) < a2 || CNST1 < a2 {
                        break;
                    }
                    i4 -= 4;
                }
                a2 *= CNST3;
                // Rayleigh quotient residual bound
                if a2 < CNST1 {
                    s = gam * (ONE - a2.sqrt()) / (ONE + a2);
                }
            }
        } else if dmin == dn2 {
            // Case 5
            *ttype = -5;
            s = QURTR * dmin;
            // Compute contribution to norm squared from I > NN-2
            let np = nn - 2 * pp;
            let mut b1 = z[at(np - 2)];
            let mut b2 = z[at(np - 6)];
            let gam = dn2;
            if z[at(np - 8)] > b2 || z[at(np - 4)] > b1 {
                return;
            }
            let mut a2 = (z[at(np - 8)] / b2) * (ONE + z[at(np - 4)] / b1);
            // Approximate contribution to norm squared from I < NN-2
            if n0 - i0 > 2 {
                b2 = z[at(nn - 13)] / z[at(nn - 15)];
                a2 += b2;
                let mut i4 = nn - 17;
                while i4 >= 4 * i0 - 1 + pp {
                    if b2 == 0.0 {
                        break;
                    }
                    b1 = b2;
                    if z[at(i4)] > z[at(i4 - 2)] {
                        return;
                    }
                    b2 *= z[at(i4)] / z[at(i4 - 2)];
                    a2 += b2;
                    if HUNDRD * fmax(b2, b1) < a2 || CNST1 < a2 {
                        break;
                    }
                    i4 -= 4;
                }
                a2 *= CNST3;
            }
            if a2 < CNST1 {
                s = gam * (ONE - a2.sqrt()) / (ONE + a2);
            }
        } else {
            // Case 6, no information to guide us
            if *ttype == -6 {
                *g += THIRD * (ONE - *g);
            } else if *ttype == -18 {
                *g = QURTR * THIRD;
            } else {
                *g = QURTR;
            }
            s = *g * dmin;
            *ttype = -6;
        }
    } else if n0in == n0 + 1 {
        // One eigenvalue just deflated. Use DMIN1, DN1 for DMIN and DN
        // (dlasq4.f:326-370)
        if dmin1 == dn1 && dmin2 == dn2 {
            // Cases 7 and 8
            *ttype = -7;
            s = THIRD * dmin1;
            if z[at(nn - 5)] > z[at(nn - 7)] {
                return;
            }
            let mut b1 = z[at(nn - 5)] / z[at(nn - 7)];
            let mut b2 = b1;
            if b2 != 0.0 {
                let mut i4 = 4 * n0 - 9 + pp;
                while i4 >= 4 * i0 - 1 + pp {
                    let a2 = b1;
                    if z[at(i4)] > z[at(i4 - 2)] {
                        return;
                    }
                    b1 *= z[at(i4)] / z[at(i4 - 2)];
                    b2 += b1;
                    if HUNDRD * fmax(b1, a2) < b2 {
                        break;
                    }
                    i4 -= 4;
                }
            }
            // label 60
            b2 = (CNST3 * b2).sqrt();
            let a2 = dmin1 / (ONE + b2 * b2);
            let gap2 = HALF * dmin2 - a2;
            if gap2 > 0.0 && gap2 > b2 * a2 {
                s = fmax(s, a2 * (ONE - CNST2 * a2 * (b2 / gap2) * b2));
            } else {
                s = fmax(s, a2 * (ONE - CNST2 * b2));
                *ttype = -8;
            }
        } else {
            // Case 9
            s = QURTR * dmin1;
            if dmin1 == dn1 {
                s = HALF * dmin1;
            }
            *ttype = -9;
        }
    } else if n0in == n0 + 2 {
        // Two eigenvalues deflated. Use DMIN2, DN2 for DMIN and DN
        // (dlasq4.f:371-407)
        if dmin2 == dn2 && TWO * z[at(nn - 5)] < z[at(nn - 7)] {
            // Cases 10 and 11
            *ttype = -10;
            s = THIRD * dmin2;
            if z[at(nn - 5)] > z[at(nn - 7)] {
                return;
            }
            let mut b1 = z[at(nn - 5)] / z[at(nn - 7)];
            let mut b2 = b1;
            if b2 != 0.0 {
                let mut i4 = 4 * n0 - 9 + pp;
                while i4 >= 4 * i0 - 1 + pp {
                    if z[at(i4)] > z[at(i4 - 2)] {
                        return;
                    }
                    b1 *= z[at(i4)] / z[at(i4 - 2)];
                    b2 += b1;
                    if HUNDRD * b1 < b2 {
                        break;
                    }
                    i4 -= 4;
                }
            }
            // label 80
            b2 = (CNST3 * b2).sqrt();
            let a2 = dmin2 / (ONE + b2 * b2);
            let gap2 = z[at(nn - 7)] + z[at(nn - 9)]
                - z[at(nn - 11)].sqrt() * z[at(nn - 9)].sqrt()
                - a2;
            if gap2 > 0.0 && gap2 > b2 * a2 {
                s = fmax(s, a2 * (ONE - CNST2 * a2 * (b2 / gap2) * b2));
            } else {
                s = fmax(s, a2 * (ONE - CNST2 * b2));
            }
        } else {
            s = QURTR * dmin2;
            *ttype = -11;
        }
    } else {
        // Case 12, more than two eigenvalues deflated. No information
        // (dlasq4.f:408-414). N0IN < N0 cannot occur (DLASQ3 only lowers N0).
        s = 0.0;
        *ttype = -12;
    }
    *tau = s;
}

/// `DLASQ5` (`SRC/dlasq5.f`): one dqds transform in ping-pong form with
/// shift `tau` (in/out: set to zero when below `EPS*(SIGMA+TAU)/2`).
/// `dnm1`, `dnm2` are `DNM1`, `DNM2` (`DN1`, `DN2` of the caller). On the
/// non-IEEE early `RETURN`s the outputs keep the values reached so far,
/// as upstream.
#[allow(clippy::too_many_arguments, clippy::many_single_char_names)]
pub fn dlasq5(
    i0: isize,
    n0: isize,
    z: &mut [f64],
    pp: isize,
    tau: &mut f64,
    sigma: f64,
    dmin: &mut f64,
    dmin1: &mut f64,
    dmin2: &mut f64,
    dn: &mut f64,
    dnm1: &mut f64,
    dnm2: &mut f64,
    ieee: bool,
    eps: f64,
) {
    const HALF: f64 = 0.5;
    if n0 - i0 - 1 <= 0 {
        return;
    }
    // dlasq5.f:177-178
    let dthresh = eps * (sigma + *tau);
    if *tau < dthresh * HALF {
        *tau = 0.0;
    }
    let tau_v = *tau;
    // TAU /= 0 and TAU = 0 differ only in the D < DTHRESH flush
    // (dlasq5.f:179-286 and 287-399)
    let flush = tau_v != 0.0;
    let mut j4 = 4 * i0 + pp - 3;
    let mut emin = z[at(j4 + 4)];
    let mut d = z[at(j4)] - tau_v;
    *dmin = d;
    *dmin1 = -z[at(j4)];
    if ieee {
        // Code for IEEE arithmetic
        j4 = 4 * i0;
        if pp == 0 {
            while j4 <= 4 * (n0 - 3) {
                z[at(j4 - 2)] = d + z[at(j4 - 1)];
                let temp = z[at(j4 + 1)] / z[at(j4 - 2)];
                d = d * temp - tau_v;
                if !flush && d < dthresh {
                    d = 0.0;
                }
                *dmin = fmin(*dmin, d);
                z[at(j4)] = z[at(j4 - 1)] * temp;
                emin = fmin(z[at(j4)], emin);
                j4 += 4;
            }
        } else {
            while j4 <= 4 * (n0 - 3) {
                z[at(j4 - 3)] = d + z[at(j4)];
                let temp = z[at(j4 + 2)] / z[at(j4 - 3)];
                d = d * temp - tau_v;
                if !flush && d < dthresh {
                    d = 0.0;
                }
                *dmin = fmin(*dmin, d);
                z[at(j4 - 1)] = z[at(j4)] * temp;
                emin = fmin(z[at(j4 - 1)], emin);
                j4 += 4;
            }
        }
        // Unroll last two steps
        *dnm2 = d;
        *dmin2 = *dmin;
        j4 = 4 * (n0 - 2) - pp;
        let mut j4p2 = j4 + 2 * pp - 1;
        z[at(j4 - 2)] = *dnm2 + z[at(j4p2)];
        z[at(j4)] = z[at(j4p2 + 2)] * (z[at(j4p2)] / z[at(j4 - 2)]);
        *dnm1 = z[at(j4p2 + 2)] * (*dnm2 / z[at(j4 - 2)]) - tau_v;
        *dmin = fmin(*dmin, *dnm1);
        *dmin1 = *dmin;
        j4 += 4;
        j4p2 = j4 + 2 * pp - 1;
        z[at(j4 - 2)] = *dnm1 + z[at(j4p2)];
        z[at(j4)] = z[at(j4p2 + 2)] * (z[at(j4p2)] / z[at(j4 - 2)]);
        *dn = z[at(j4p2 + 2)] * (*dnm1 / z[at(j4 - 2)]) - tau_v;
        *dmin = fmin(*dmin, *dn);
    } else {
        // Code for non IEEE arithmetic
        j4 = 4 * i0;
        if pp == 0 {
            while j4 <= 4 * (n0 - 3) {
                z[at(j4 - 2)] = d + z[at(j4 - 1)];
                if d < 0.0 {
                    return;
                }
                z[at(j4)] = z[at(j4 + 1)] * (z[at(j4 - 1)] / z[at(j4 - 2)]);
                d = z[at(j4 + 1)] * (d / z[at(j4 - 2)]) - tau_v;
                if !flush && d < dthresh {
                    d = 0.0;
                }
                *dmin = fmin(*dmin, d);
                emin = fmin(emin, z[at(j4)]);
                j4 += 4;
            }
        } else {
            while j4 <= 4 * (n0 - 3) {
                z[at(j4 - 3)] = d + z[at(j4)];
                if d < 0.0 {
                    return;
                }
                z[at(j4 - 1)] = z[at(j4 + 2)] * (z[at(j4)] / z[at(j4 - 3)]);
                d = z[at(j4 + 2)] * (d / z[at(j4 - 3)]) - tau_v;
                if !flush && d < dthresh {
                    d = 0.0;
                }
                *dmin = fmin(*dmin, d);
                emin = fmin(emin, z[at(j4 - 1)]);
                j4 += 4;
            }
        }
        // Unroll last two steps
        *dnm2 = d;
        *dmin2 = *dmin;
        j4 = 4 * (n0 - 2) - pp;
        let mut j4p2 = j4 + 2 * pp - 1;
        z[at(j4 - 2)] = *dnm2 + z[at(j4p2)];
        if *dnm2 < 0.0 {
            return;
        }
        z[at(j4)] = z[at(j4p2 + 2)] * (z[at(j4p2)] / z[at(j4 - 2)]);
        *dnm1 = z[at(j4p2 + 2)] * (*dnm2 / z[at(j4 - 2)]) - tau_v;
        *dmin = fmin(*dmin, *dnm1);
        *dmin1 = *dmin;
        j4 += 4;
        j4p2 = j4 + 2 * pp - 1;
        z[at(j4 - 2)] = *dnm1 + z[at(j4p2)];
        if *dnm1 < 0.0 {
            return;
        }
        z[at(j4)] = z[at(j4p2 + 2)] * (z[at(j4p2)] / z[at(j4 - 2)]);
        *dn = z[at(j4p2 + 2)] * (*dnm1 / z[at(j4 - 2)]) - tau_v;
        *dmin = fmin(*dmin, *dn);
    }
    // dlasq5.f:401-402
    z[at(j4 + 2)] = *dn;
    z[at(4 * n0 - pp)] = emin;
}

/// `DLASQ6` (`SRC/dlasq6.f`): one dqd (zero-shift) transform in ping-pong
/// form, with protection against underflow and overflow.
#[allow(clippy::too_many_arguments, clippy::many_single_char_names)]
pub fn dlasq6(
    i0: isize,
    n0: isize,
    z: &mut [f64],
    pp: isize,
    dmin: &mut f64,
    dmin1: &mut f64,
    dmin2: &mut f64,
    dn: &mut f64,
    dnm1: &mut f64,
    dnm2: &mut f64,
) {
    if n0 - i0 - 1 <= 0 {
        return;
    }
    // dlasq6.f:154-200
    let safmin = dlamch::SFMIN;
    let mut j4 = 4 * i0 + pp - 3;
    let mut emin = z[at(j4 + 4)];
    let mut d = z[at(j4)];
    *dmin = d;
    j4 = 4 * i0;
    if pp == 0 {
        while j4 <= 4 * (n0 - 3) {
            z[at(j4 - 2)] = d + z[at(j4 - 1)];
            if z[at(j4 - 2)] == 0.0 {
                z[at(j4)] = 0.0;
                d = z[at(j4 + 1)];
                *dmin = d;
                emin = 0.0;
            } else if safmin * z[at(j4 + 1)] < z[at(j4 - 2)]
                && safmin * z[at(j4 - 2)] < z[at(j4 + 1)]
            {
                let temp = z[at(j4 + 1)] / z[at(j4 - 2)];
                z[at(j4)] = z[at(j4 - 1)] * temp;
                d *= temp;
            } else {
                z[at(j4)] = z[at(j4 + 1)] * (z[at(j4 - 1)] / z[at(j4 - 2)]);
                d = z[at(j4 + 1)] * (d / z[at(j4 - 2)]);
            }
            *dmin = fmin(*dmin, d);
            emin = fmin(emin, z[at(j4)]);
            j4 += 4;
        }
    } else {
        while j4 <= 4 * (n0 - 3) {
            z[at(j4 - 3)] = d + z[at(j4)];
            if z[at(j4 - 3)] == 0.0 {
                z[at(j4 - 1)] = 0.0;
                d = z[at(j4 + 2)];
                *dmin = d;
                emin = 0.0;
            } else if safmin * z[at(j4 + 2)] < z[at(j4 - 3)]
                && safmin * z[at(j4 - 3)] < z[at(j4 + 2)]
            {
                let temp = z[at(j4 + 2)] / z[at(j4 - 3)];
                z[at(j4 - 1)] = z[at(j4)] * temp;
                d *= temp;
            } else {
                z[at(j4 - 1)] = z[at(j4 + 2)] * (z[at(j4)] / z[at(j4 - 3)]);
                d = z[at(j4 + 2)] * (d / z[at(j4 - 3)]);
            }
            *dmin = fmin(*dmin, d);
            emin = fmin(emin, z[at(j4 - 1)]);
            j4 += 4;
        }
    }
    // Unroll last two steps (dlasq6.f:204-246)
    *dnm2 = d;
    *dmin2 = *dmin;
    j4 = 4 * (n0 - 2) - pp;
    let mut j4p2 = j4 + 2 * pp - 1;
    z[at(j4 - 2)] = *dnm2 + z[at(j4p2)];
    if z[at(j4 - 2)] == 0.0 {
        z[at(j4)] = 0.0;
        *dnm1 = z[at(j4p2 + 2)];
        *dmin = *dnm1;
        emin = 0.0;
    } else if safmin * z[at(j4p2 + 2)] < z[at(j4 - 2)]
        && safmin * z[at(j4 - 2)] < z[at(j4p2 + 2)]
    {
        let temp = z[at(j4p2 + 2)] / z[at(j4 - 2)];
        z[at(j4)] = z[at(j4p2)] * temp;
        *dnm1 = *dnm2 * temp;
    } else {
        z[at(j4)] = z[at(j4p2 + 2)] * (z[at(j4p2)] / z[at(j4 - 2)]);
        *dnm1 = z[at(j4p2 + 2)] * (*dnm2 / z[at(j4 - 2)]);
    }
    *dmin = fmin(*dmin, *dnm1);
    *dmin1 = *dmin;
    j4 += 4;
    j4p2 = j4 + 2 * pp - 1;
    z[at(j4 - 2)] = *dnm1 + z[at(j4p2)];
    if z[at(j4 - 2)] == 0.0 {
        z[at(j4)] = 0.0;
        *dn = z[at(j4p2 + 2)];
        *dmin = *dn;
        emin = 0.0;
    } else if safmin * z[at(j4p2 + 2)] < z[at(j4 - 2)]
        && safmin * z[at(j4 - 2)] < z[at(j4p2 + 2)]
    {
        let temp = z[at(j4p2 + 2)] / z[at(j4 - 2)];
        z[at(j4)] = z[at(j4p2)] * temp;
        *dn = *dnm1 * temp;
    } else {
        z[at(j4)] = z[at(j4p2 + 2)] * (z[at(j4p2)] / z[at(j4 - 2)]);
        *dn = z[at(j4p2 + 2)] * (*dnm1 / z[at(j4 - 2)]);
    }
    *dmin = fmin(*dmin, *dn);
    z[at(j4 + 2)] = *dn;
    z[at(4 * n0 - pp)] = emin;
}
