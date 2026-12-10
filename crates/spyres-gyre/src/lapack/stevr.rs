// SPDX-License-Identifier: GPL-3.0-only
//! `DSTEVR` for eigenvalues only (`JOBZ = 'N'`), as LAPACK95's `LA_STEVR`
//! (`DSTEVR_F95`, LAPACK95 `SRC/la_dstevr.f90`) calls it for GYRE's
//! `tar_eigen_m` (`LA_STEVR(D, E, W, IL=i, IU=i)`).
//!
//! Transcribed from Reference LAPACK 3.12.0 (tag `v3.12.0`):
//! `SRC/dstevr.f` (sha256 `ef51f0bd...e309832`), `SRC/dstebz.f`
//! (`219d471f...e19343`), `SRC/dlaebz.f` (`71cac223...117a88`) and
//! `SRC/dlanst.f` (`3197b2e4...efa1f83`). In the MESA SDK `crmath` math slot
//! `dstebz.o` calls CRMATH's `log` (`__crmath_MOD_log_r_dp_`), reproduced
//! with [`spyres_math::log`]. `ILAENV(1, 'DSTEBZ', ...)` is 1, so `NB = 0`
//! and `DLAEBZ` runs its scalar loop; the vector loop is transcribed too.
//!
//! With `JOBZ = 'N'` and `RANGE = 'I'`, `DSTEVR` never reaches `DSTERF`,
//! `DSTEMR` or `DSTEIN` unless `IL = 1` and `IU = N`, which with `N = 1`
//! returns before them. `LA_STEVR` without `IL`/`IU` (`RANGE = 'A'`,
//! `DSTERF`) is not a call GYRE makes, so only [`la_stevr_index`] exists.

// LAPACK's INTEGER counts are bounded by the matrix order (a few tens in
// GYRE), so the usize/i32 conversions cannot truncate.
#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]

use spyres_mtx::lapack::dlamch;

use crate::GyreError;

/// Fortran `MAX(a, b)` (`a > b ? a : b`).
fn fmax(a: f64, b: f64) -> f64 {
    if a > b {
        a
    } else {
        b
    }
}

/// Fortran `MIN(a, b)` (`a < b ? a : b`).
fn fmin(a: f64, b: f64) -> f64 {
    if a < b {
        a
    } else {
        b
    }
}

/// `DLANST('M', N, D, E)` (`SRC/dlanst.f:120-135`): the largest absolute
/// entry, NaN propagating.
#[must_use]
pub fn dlanst_m(d: &[f64], e: &[f64]) -> f64 {
    let n = d.len();
    if n == 0 {
        return 0.0;
    }
    let mut anorm = d[n - 1].abs();
    for i in 0..n - 1 {
        let sum = d[i].abs();
        if anorm < sum || sum.is_nan() {
            anorm = sum;
        }
        let sum = e[i].abs();
        if anorm < sum || sum.is_nan() {
            anorm = sum;
        }
    }
    anorm
}

/// `DLAEBZ(IJOB, NITMAX, N, MMAX, MINP, NBMIN, ABSTOL, RELTOL, PIVMIN, D, E,
/// E2, NVAL, AB, C, MOUT, NAB, WORK, IWORK, INFO)` (`SRC/dlaebz.f`).
/// `ab` and `nab` are `(MMAX, 2)` column-major; `c`, `nval`, `work` and
/// `iwork` have `MMAX` elements. Returns `(MOUT, INFO)`.
#[allow(clippy::too_many_arguments, clippy::cast_possible_wrap)]
fn dlaebz(
    ijob: i32,
    nitmax: i32,
    n: usize,
    mmax: usize,
    minp: usize,
    nbmin: i32,
    abstol: f64,
    reltol: f64,
    pivmin: f64,
    d: &[f64],
    e2: &[f64],
    nval: &mut [i32],
    ab: &mut [f64],
    c: &mut [f64],
    nab: &mut [i32],
    work: &mut [f64],
    iwork: &mut [i32],
) -> (usize, i32) {
    let a = |ji: usize, jp: usize| (ji - 1) + mmax * (jp - 1);
    if !(1..=3).contains(&ijob) {
        return (0, -1);
    }
    if ijob == 1 {
        let mut mout: i32 = 0;
        for ji in 1..=minp {
            for jp in 1..=2 {
                let mut tmp1 = d[0] - ab[a(ji, jp)];
                if tmp1.abs() < pivmin {
                    tmp1 = -pivmin;
                }
                nab[a(ji, jp)] = 0;
                if tmp1 <= 0.0 {
                    nab[a(ji, jp)] = 1;
                }
                for j in 2..=n {
                    tmp1 = d[j - 1] - e2[j - 2] / tmp1 - ab[a(ji, jp)];
                    if tmp1.abs() < pivmin {
                        tmp1 = -pivmin;
                    }
                    if tmp1 <= 0.0 {
                        nab[a(ji, jp)] += 1;
                    }
                }
            }
            mout += nab[a(ji, 2)] - nab[a(ji, 1)];
        }
        return (usize::try_from(mout).unwrap_or(0), 0);
    }
    let mut kf = 1_usize;
    let mut kl = minp;
    if ijob == 2 {
        for ji in 1..=minp {
            c[ji - 1] = 0.5 * (ab[a(ji, 1)] + ab[a(ji, 2)]);
        }
    }
    let mut info = 0_i32;
    for _jit in 1..=nitmax {
        if (kl + 1 - kf) as i32 >= nbmin && nbmin > 0 {
            for ji in kf..=kl {
                work[ji - 1] = d[0] - c[ji - 1];
                iwork[ji - 1] = 0;
                if work[ji - 1] <= pivmin {
                    iwork[ji - 1] = 1;
                    work[ji - 1] = fmin(work[ji - 1], -pivmin);
                }
                for j in 2..=n {
                    work[ji - 1] =
                        d[j - 1] - e2[j - 2] / work[ji - 1] - c[ji - 1];
                    if work[ji - 1] <= pivmin {
                        iwork[ji - 1] += 1;
                        work[ji - 1] = fmin(work[ji - 1], -pivmin);
                    }
                }
            }
            if ijob <= 2 {
                let mut klnew = kl;
                for ji in kf..=kl {
                    iwork[ji - 1] = nab[a(ji, 2)]
                        .min(nab[a(ji, 1)].max(iwork[ji - 1]));
                    if iwork[ji - 1] == nab[a(ji, 2)] {
                        ab[a(ji, 2)] = c[ji - 1];
                    } else if iwork[ji - 1] == nab[a(ji, 1)] {
                        ab[a(ji, 1)] = c[ji - 1];
                    } else {
                        klnew += 1;
                        if klnew <= mmax {
                            ab[a(klnew, 2)] = ab[a(ji, 2)];
                            nab[a(klnew, 2)] = nab[a(ji, 2)];
                            ab[a(klnew, 1)] = c[ji - 1];
                            nab[a(klnew, 1)] = iwork[ji - 1];
                            ab[a(ji, 2)] = c[ji - 1];
                            nab[a(ji, 2)] = iwork[ji - 1];
                        } else {
                            info = mmax as i32 + 1;
                        }
                    }
                }
                if info != 0 {
                    return (kl, info);
                }
                kl = klnew;
            } else {
                for ji in kf..=kl {
                    if iwork[ji - 1] <= nval[ji - 1] {
                        ab[a(ji, 1)] = c[ji - 1];
                        nab[a(ji, 1)] = iwork[ji - 1];
                    }
                    if iwork[ji - 1] >= nval[ji - 1] {
                        ab[a(ji, 2)] = c[ji - 1];
                        nab[a(ji, 2)] = iwork[ji - 1];
                    }
                }
            }
        } else {
            let mut klnew = kl;
            for ji in kf..=kl {
                let tmp1 = c[ji - 1];
                let mut tmp2 = d[0] - tmp1;
                let mut itmp1 = 0_i32;
                if tmp2 <= pivmin {
                    itmp1 = 1;
                    tmp2 = fmin(tmp2, -pivmin);
                }
                for j in 2..=n {
                    tmp2 = d[j - 1] - e2[j - 2] / tmp2 - tmp1;
                    if tmp2 <= pivmin {
                        itmp1 += 1;
                        tmp2 = fmin(tmp2, -pivmin);
                    }
                }
                if ijob <= 2 {
                    itmp1 = nab[a(ji, 2)].min(nab[a(ji, 1)].max(itmp1));
                    if itmp1 == nab[a(ji, 2)] {
                        ab[a(ji, 2)] = tmp1;
                    } else if itmp1 == nab[a(ji, 1)] {
                        ab[a(ji, 1)] = tmp1;
                    } else if klnew < mmax {
                        klnew += 1;
                        ab[a(klnew, 2)] = ab[a(ji, 2)];
                        nab[a(klnew, 2)] = nab[a(ji, 2)];
                        ab[a(klnew, 1)] = tmp1;
                        nab[a(klnew, 1)] = itmp1;
                        ab[a(ji, 2)] = tmp1;
                        nab[a(ji, 2)] = itmp1;
                    } else {
                        return (kl, mmax as i32 + 1);
                    }
                } else {
                    if itmp1 <= nval[ji - 1] {
                        ab[a(ji, 1)] = tmp1;
                        nab[a(ji, 1)] = itmp1;
                    }
                    if itmp1 >= nval[ji - 1] {
                        ab[a(ji, 2)] = tmp1;
                        nab[a(ji, 2)] = itmp1;
                    }
                }
            }
            kl = klnew;
        }
        let mut kfnew = kf;
        for ji in kf..=kl {
            let tmp1 = (ab[a(ji, 2)] - ab[a(ji, 1)]).abs();
            let tmp2 = fmax(ab[a(ji, 2)].abs(), ab[a(ji, 1)].abs());
            if tmp1 < fmax(fmax(abstol, pivmin), reltol * tmp2)
                || nab[a(ji, 1)] >= nab[a(ji, 2)]
            {
                if ji > kfnew {
                    let (t1, t2) = (ab[a(ji, 1)], ab[a(ji, 2)]);
                    let (i1, i2) = (nab[a(ji, 1)], nab[a(ji, 2)]);
                    ab[a(ji, 1)] = ab[a(kfnew, 1)];
                    ab[a(ji, 2)] = ab[a(kfnew, 2)];
                    nab[a(ji, 1)] = nab[a(kfnew, 1)];
                    nab[a(ji, 2)] = nab[a(kfnew, 2)];
                    ab[a(kfnew, 1)] = t1;
                    ab[a(kfnew, 2)] = t2;
                    nab[a(kfnew, 1)] = i1;
                    nab[a(kfnew, 2)] = i2;
                    if ijob == 3 {
                        nval.swap(ji - 1, kfnew - 1);
                    }
                }
                kfnew += 1;
            }
        }
        kf = kfnew;
        for ji in kf..=kl {
            c[ji - 1] = 0.5 * (ab[a(ji, 1)] + ab[a(ji, 2)]);
        }
        if kf > kl {
            break;
        }
    }
    info = ((kl + 1) as i32 - kf as i32).max(0);
    (kl, info)
}

/// Output of [`dstebz_i`].
#[derive(Debug, Clone, PartialEq)]
pub struct Stebz {
    /// Number of eigenvalues found, `M`.
    pub m: usize,
    /// `W(1:M)`.
    pub w: Vec<f64>,
    /// `INFO`.
    pub info: i32,
}

/// `DSTEBZ('I', ORDER, N, VL, VU, IL, IU, ABSTOL, D, E, ...)`
/// (`SRC/dstebz.f`) for `RANGE = 'I'` (`ORDER = 'E'` when `order_e`).
///
/// Argument errors give `INFO < 0` as `XERBLA` would report.
#[allow(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap
)]
#[must_use]
pub fn dstebz_i(
    order_e: bool,
    il: usize,
    iu: usize,
    abstol: f64,
    d: &[f64],
    e: &[f64],
) -> Stebz {
    let n = d.len();
    let fudge = 2.1;
    let relfac = 2.0;
    // Argument checks (`:333-356`).
    if il < 1 || il > n.max(1) {
        return Stebz { m: 0, w: Vec::new(), info: -6 };
    }
    if iu < n.min(il) || iu > n {
        return Stebz { m: 0, w: Vec::new(), info: -7 };
    }
    let mut m = 0_usize;
    if n == 0 {
        return Stebz { m, w: Vec::new(), info: 0 };
    }
    // IL = 1, IU = N is RANGE = 'A'.
    let mut irange = 3;
    if il == 1 && iu == n {
        irange = 1;
    }
    let safemn = dlamch::SFMIN;
    let ulp = dlamch::PREC;
    let rtoli = ulp * relfac;
    let nb = 0; // ILAENV(1, 'DSTEBZ', ...) = 1
    let mut w = vec![0.0_f64; n];
    let mut iblock = vec![0_i32; n];
    if n == 1 {
        w[0] = d[0];
        return Stebz { m: 1, w: vec![d[0]], info: 0 };
    }
    // Splitting (`:400-418`); work(1:n-1) holds E**2 or 0.
    let mut work = vec![0.0_f64; 4 * n.max(3) + 8];
    let mut isplit = vec![0_usize; n];
    let mut nsplit = 1_usize;
    work[n - 1] = 0.0;
    let mut pivmin = 1.0;
    for j in 2..=n {
        let tmp1 = e[j - 2] * e[j - 2];
        if (d[j - 1] * d[j - 2]).abs() * (ulp * ulp) + safemn > tmp1 {
            isplit[nsplit - 1] = j - 1;
            nsplit += 1;
            work[j - 2] = 0.0;
        } else {
            work[j - 2] = tmp1;
            pivmin = fmax(pivmin, tmp1);
        }
    }
    isplit[nsplit - 1] = n;
    pivmin *= safemn;
    let (mut wl, mut wu, mut wlu, mut wul) = (0.0, 0.0, 0.0, 0.0);
    let (mut nwl, mut nwu): (i32, i32);
    if irange == 3 {
        // Gershgorin interval and DLAEBZ(3, ...) for the IL-th and IU-th
        // eigenvalues (`:423-488`).
        let mut gu = d[0];
        let mut gl = d[0];
        let mut tmp1 = 0.0;
        for j in 1..n {
            let tmp2 = work[j - 1].sqrt();
            gu = fmax(gu, d[j - 1] + tmp1 + tmp2);
            gl = fmin(gl, d[j - 1] - tmp1 - tmp2);
            tmp1 = tmp2;
        }
        gu = fmax(gu, d[n - 1] + tmp1);
        gl = fmin(gl, d[n - 1] - tmp1);
        let tnorm = fmax(gl.abs(), gu.abs());
        gl = gl - fudge * tnorm * ulp * n as f64 - fudge * 2.0 * pivmin;
        gu = gu + fudge * tnorm * ulp * n as f64 + fudge * pivmin;
        let itmax = ((spyres_math::log(tnorm + pivmin) - spyres_math::log(pivmin))
            / spyres_math::log(2.0)) as i32
            + 2;
        let atoli = if abstol <= 0.0 { ulp * tnorm } else { abstol };
        // AB(2,2) = WORK(N+1:N+4), C = WORK(N+5:N+6), NAB = IWORK(1:4),
        // NVAL = IWORK(5:6).
        let mut ab = [gl, gl, gu, gu];
        let mut c = [gl, gu];
        let mut nab = [-1, -1, n as i32 + 1, n as i32 + 1];
        let mut nval = [il as i32 - 1, iu as i32];
        let mut wk = [0.0; 2];
        let mut iwk = [0; 2];
        let (_iout, _iinfo) = dlaebz(
            3,
            itmax,
            n,
            2,
            2,
            nb,
            atoli,
            rtoli,
            pivmin,
            d,
            &work[..n],
            &mut nval,
            &mut ab,
            &mut c,
            &mut nab,
            &mut wk,
            &mut iwk,
        );
        if nval[1] == iu as i32 {
            wl = ab[0];
            wlu = ab[2];
            nwl = nab[0];
            wu = ab[3];
            wul = ab[1];
            nwu = nab[3];
        } else {
            wl = ab[1];
            wlu = ab[3];
            nwl = nab[1];
            wu = ab[2];
            wul = ab[0];
            nwu = nab[2];
        }
        if nwl < 0 || nwl >= n as i32 || nwu < 1 || nwu > n as i32 {
            return Stebz { m: 0, w: Vec::new(), info: 4 };
        }
    } else {
        // RANGE = 'A' (`:490-511`): TNORM only feeds ATOLI, which is
        // recomputed per block below.
        let _ = &mut wl;
        let _ = &mut wu;
    }
    // Blocks (`:515-597`).
    m = 0;
    let mut iend = 0_usize;
    let mut ncnvrg = false;
    nwl = 0;
    nwu = 0;
    for jb in 1..=nsplit {
        let ioff = iend;
        let ibegin = ioff + 1;
        iend = isplit[jb - 1];
        let inn = iend - ioff;
        if inn == 1 {
            let db = d[ibegin - 1];
            if irange == 1 || wl >= db - pivmin {
                nwl += 1;
            }
            if irange == 1 || wu >= db - pivmin {
                nwu += 1;
            }
            if irange == 1 || (wl < db - pivmin && wu >= db - pivmin) {
                m += 1;
                w[m - 1] = db;
                iblock[m - 1] = jb as i32;
            }
            continue;
        }
        let mut gu = d[ibegin - 1];
        let mut gl = d[ibegin - 1];
        let mut tmp1 = 0.0;
        for j in ibegin..iend {
            let tmp2 = e[j - 1].abs();
            gu = fmax(gu, d[j - 1] + tmp1 + tmp2);
            gl = fmin(gl, d[j - 1] - tmp1 - tmp2);
            tmp1 = tmp2;
        }
        gu = fmax(gu, d[iend - 1] + tmp1);
        gl = fmin(gl, d[iend - 1] - tmp1);
        let bnorm = fmax(gl.abs(), gu.abs());
        gl = gl - fudge * bnorm * ulp * inn as f64 - fudge * pivmin;
        gu = gu + fudge * bnorm * ulp * inn as f64 + fudge * pivmin;
        let atoli = if abstol <= 0.0 {
            ulp * fmax(gl.abs(), gu.abs())
        } else {
            abstol
        };
        if irange > 1 {
            if gu < wl {
                nwl += inn as i32;
                nwu += inn as i32;
                continue;
            }
            gl = fmax(gl, wl);
            gu = fmin(gu, wu);
            if gl >= gu {
                continue;
            }
        }
        // AB(IN,2) = WORK(N+1:N+2*IN), C = WORK(N+2*IN+1:...),
        // NAB = IWORK(1:2*IN), E2 = WORK(IBEGIN:), DLAEBZ's WORK =
        // WORK(IBEGIN:) is not touched in the scalar loop.
        let mut ab = vec![0.0_f64; 2 * inn];
        ab[0] = gl;
        ab[inn] = gu;
        let mut c = vec![0.0_f64; inn];
        let mut nab = vec![0_i32; 2 * inn];
        let mut idumma = vec![0_i32; inn];
        let e2: Vec<f64> = work[ibegin - 1..iend].to_vec();
        let mut wk = vec![0.0_f64; inn];
        let mut iwk = vec![0_i32; inn];
        let (im, _) = dlaebz(
            1, 0, inn, inn, 1, nb, atoli, rtoli, pivmin,
            &d[ibegin - 1..iend], &e2, &mut idumma, &mut ab, &mut c,
            &mut nab, &mut wk, &mut iwk,
        );
        nwl += nab[0];
        nwu += nab[inn];
        let iwoff = m as i32 - nab[0];
        let itmax = ((spyres_math::log(gu - gl + pivmin) - spyres_math::log(pivmin))
            / spyres_math::log(2.0)) as i32
            + 2;
        let (iout, iinfo) = dlaebz(
            2, itmax, inn, inn, 1, nb, atoli, rtoli, pivmin,
            &d[ibegin - 1..iend], &e2, &mut idumma, &mut ab, &mut c,
            &mut nab, &mut wk, &mut iwk,
        );
        for j in 1..=iout {
            let tmp1 = 0.5 * (ab[j - 1] + ab[j - 1 + inn]);
            let ib = if j as i32 > iout as i32 - iinfo {
                ncnvrg = true;
                -(jb as i32)
            } else {
                jb as i32
            };
            for je in (nab[j - 1] + 1 + iwoff)..=(nab[j - 1 + inn] + iwoff) {
                let je = usize::try_from(je - 1).unwrap_or(0);
                w[je] = tmp1;
                iblock[je] = ib;
            }
        }
        m += im;
    }
    let mut toofew = false;
    if irange == 3 {
        // Discard extra eigenvalues (`:601-669`).
        let mut idiscl = il as i32 - 1 - nwl;
        let mut idiscu = nwu - iu as i32;
        if idiscl > 0 || idiscu > 0 {
            let mut im = 0;
            for je in 0..m {
                if w[je] <= wlu && idiscl > 0 {
                    idiscl -= 1;
                } else if w[je] >= wul && idiscu > 0 {
                    idiscu -= 1;
                } else {
                    w[im] = w[je];
                    iblock[im] = iblock[je];
                    im += 1;
                }
            }
            m = im;
        }
        if idiscl > 0 || idiscu > 0 {
            if idiscl > 0 {
                let mut wkill = wu;
                for _ in 0..idiscl {
                    let mut iw = 0;
                    for je in 1..=m {
                        if iblock[je - 1] != 0 && (w[je - 1] < wkill || iw == 0) {
                            iw = je;
                            wkill = w[je - 1];
                        }
                    }
                    iblock[iw - 1] = 0;
                }
            }
            if idiscu > 0 {
                let mut wkill = wl;
                for _ in 0..idiscu {
                    let mut iw = 0;
                    for je in 1..=m {
                        if iblock[je - 1] != 0 && (w[je - 1] > wkill || iw == 0) {
                            iw = je;
                            wkill = w[je - 1];
                        }
                    }
                    iblock[iw - 1] = 0;
                }
            }
            let mut im = 0;
            for je in 0..m {
                if iblock[je] != 0 {
                    w[im] = w[je];
                    iblock[im] = iblock[je];
                    im += 1;
                }
            }
            m = im;
        }
        if idiscl < 0 || idiscu < 0 {
            toofew = true;
        }
    }
    // ORDER = 'E' with several blocks: selection sort (`:673-693`).
    if order_e && nsplit > 1 {
        for je in 0..m.saturating_sub(1) {
            let mut ie = None;
            let mut tmp1 = w[je];
            for j in je + 1..m {
                if w[j] < tmp1 {
                    ie = Some(j);
                    tmp1 = w[j];
                }
            }
            if let Some(ie) = ie {
                w[ie] = w[je];
                iblock.swap(ie, je);
                w[je] = tmp1;
            }
        }
    }
    let mut info = 0;
    if ncnvrg {
        info += 1;
    }
    if toofew {
        info += 2;
    }
    w.truncate(m);
    Stebz { m, w, info }
}

/// `LA_STEVR(D, E, W, IL=i, IU=i)` (LAPACK95 `DSTEVR_F95`, then
/// `DSTEVR('N', 'I', ...)`), the only form GYRE calls: the `i`-th
/// (1-based) eigenvalue of the symmetric tridiagonal matrix with diagonal
/// `d` and off-diagonal `e(1:n-1)` (`e` has `n` elements, as `DSTEVR_F95`
/// requires), written to `w[0]`. `DSTEVR` scales `d` and `e` in place when
/// the matrix norm is tiny or huge and leaves them scaled, as upstream
/// does. With `IL = IU`, `DSTEVR`'s `DSTERF` branch (`IL = 1, IU = N`)
/// needs `N = 1`, which returns before it.
///
/// # Errors
///
/// [`GyreError::Abort`] where `ERINFO` stops the program (any nonzero
/// `INFO`, `INFO` being absent in GYRE's calls).
#[allow(clippy::cast_possible_wrap)]
pub fn la_stevr_index(
    d: &mut [f64],
    e: &mut [f64],
    w: &mut [f64],
    i: usize,
) -> Result<(), GyreError> {
    let stop = || GyreError::Abort("Program terminated in LAPACK95 subroutine LA_STEVR");
    let n = d.len();
    // DSTEVR_F95 argument checks (`la_dstevr.f90`).
    if (e.len() != n && n != 0) || w.len() != n || (i < 1 && n > 0) || n < i {
        return Err(stop());
    }
    if n == 0 {
        return Ok(());
    }
    // DSTEVR (`SRC/dstevr.f:420-560`), JOBZ = 'N', RANGE = 'I'.
    if n == 1 {
        w[0] = d[0];
        return Ok(());
    }
    let safmin = dlamch::SFMIN;
    let eps = dlamch::PREC;
    let smlnum = safmin / eps;
    let bignum = 1.0 / smlnum;
    let rmin = smlnum.sqrt();
    let rmax = fmin(bignum.sqrt(), 1.0 / safmin.sqrt().sqrt());
    let tnrm = dlanst_m(d, &e[..n - 1]);
    let mut sigma = 1.0;
    let mut iscale = false;
    if tnrm > 0.0 && tnrm < rmin {
        iscale = true;
        sigma = rmin / tnrm;
    } else if tnrm > rmax {
        iscale = true;
        sigma = rmax / tnrm;
    }
    if iscale {
        spyres_mtx::lapack::blas::dscal(n, sigma, d, 1);
        spyres_mtx::lapack::blas::dscal(n - 1, sigma, e, 1);
    }
    // ABSTOL = 2*DLAMCH('Safe minimum') (`DSTEVR_F95`).
    let abstol = 2.0 * safmin;
    let r = dstebz_i(true, i, i, abstol, d, &e[..n - 1]);
    w[..r.m].copy_from_slice(&r.w);
    if iscale {
        let imax = if r.info == 0 { r.m } else { usize::try_from(r.info - 1).unwrap_or(0) };
        spyres_mtx::lapack::blas::dscal(imax, 1.0 / sigma, w, 1);
    }
    if r.info != 0 {
        return Err(stop());
    }
    Ok(())
}
