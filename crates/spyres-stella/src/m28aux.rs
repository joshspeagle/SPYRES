// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust port of STELLA's `M28BYS`/`M30BYS`/`M28DYS`/`M28CYS`/`M30CYS`/
//! `M28CYN`/`M30CYN` refactorization and triangular-solve routines (`#172`).
//!
//! Covers `stella/strad/m28aux.f:648-1266`.
//!
//! Preserves upstream quirks tracked under `#1759`:
//! - `m28aux.f:689` (`M28BYS`, `#2160`): passes shifted `&a[idisp[0]-1..]` with
//!   **unshifted** `icn` to [`f01brq`].
//! - `m28aux.f:711,722` (`M28BYS`, `#2164`): stores `iw[0] = ir` only on noisy
//!   `ifail == 6`, and skips `p01abf` on noisy `ifail == 7`.
//! - `m28aux.f:767-770,777-780` (`M30BYS`, `#2161`): inverted `w[j] == 0.0`
//!   check when recording workspace indices to clear in `iw(kiw, 2)`, leaving
//!   previously nonzero `w` entries stale across rows.
//! - `m28aux.f:1130-1131,1146-1147,1183-1184` (`M30CYN`, `#2162`): early
//!   `ifail = 13` overflow return does not restore `ip[n-1]` negated at line
//!   `1109`; overflow guards exist only for `mtype == 1`.

#![allow(clippy::many_single_char_names)]

use std::cmp::Ordering;

use crate::f01br::{f01brq, idx};
use crate::nag_io::{p01abf, x04aaf, x04abf, x04baf, NagState};
use crate::StellaError;

/// `M28BYS(N, NZ, A, LICN, IVECT, JVECT, ICN, IKEEP, IW, W, GROW, EPS, RMIN,
/// ABORT, IDISP, IFAIL)` (`stella/strad/m28aux.f:648-731`).
///
/// Refactorizes a matrix with the same sparsity pattern as a prior
/// [`crate::m28y12()`] call.
///
/// # Errors
///
/// Returns [`StellaError::NagFailure`] when upstream invokes `P01ABF` ->
/// `P01ABZ` (`STOP`), or [`StellaError::UpstreamOutOfBounds`] (`#2159`) if
/// [`f01brq`] encounters an out-of-bounds `icn` subscript.
///
/// # Panics
///
/// Panics if workspace slices are shorter than required for `n`, `nz`, and
/// `licn`.
#[allow(clippy::too_many_arguments)]
pub fn m28bys(
    state: &mut NagState,
    n: i32,
    nz: i32,
    a: &mut [f64],
    licn: i32,
    ivect: &[i32],
    jvect: &[i32],
    icn: &mut [i32],
    ikeep: &[i32],
    iw: &mut [i32],
    w: &mut [f64],
    grow: bool,
    eps: f64,
    rmin: &mut f64,
    abort: bool,
    idisp: &[i32; 2],
    ifail: &mut i32,
) -> Result<(), StellaError> {
    let isave = *ifail;
    let mut nerr = 0_i32;
    x04aaf(state, 0, &mut nerr);
    let mut ir = 0_i32;
    let mut skip_to_120 = false;

    if n <= 0 {
        *ifail = 1;
        skip_to_120 = true;
    } else if nz <= 0 {
        *ifail = 2;
        skip_to_120 = true;
    } else if licn < nz {
        *ifail = 3;
        skip_to_120 = true;
    }

    if !skip_to_120 {
        let n_us = usize::try_from(n).expect("positive n");
        let (iw_low, iw1) = iw.split_at_mut(2 * n_us);
        m28dys(
            state,
            n,
            a,
            licn,
            ivect,
            jvect,
            nz,
            icn,
            &ikeep[..n_us],
            &ikeep[3 * n_us..4 * n_us],
            &ikeep[4 * n_us..5 * n_us],
            &ikeep[n_us..2 * n_us],
            &ikeep[2 * n_us..3 * n_us],
            iw1,
            iw_low,
            &mut w[0],
            abort,
            idisp,
            ifail,
        );
        let wmax = w[0];
        if *ifail == 0 {
            *ifail = isave;
            m30bys(
                n,
                icn,
                a,
                licn,
                &ikeep[..n_us],
                &ikeep[3 * n_us..4 * n_us],
                idisp,
                &ikeep[n_us..2 * n_us],
                &ikeep[2 * n_us..3 * n_us],
                w,
                iw_low,
                eps,
                rmin,
                ifail,
            );
            if *ifail < 0 {
                ir = -*ifail;
                *ifail = 6;
            } else {
                if *ifail > 0 {
                    ir = *ifail;
                    *ifail = 7;
                }
                let i1 = idisp[0];
                let iend = licn - i1 + 1;
                if grow {
                    // m28aux.f:689: passes unshifted icn with shifted a[i1-1..].
                    f01brq(
                        n,
                        icn,
                        &a[idx(i1)..],
                        iend,
                        &ikeep[..n_us],
                        &ikeep[3 * n_us..4 * n_us],
                        w,
                    )?;
                    w[0] += wmax;
                }
                if *ifail == 0 {
                    return Ok(());
                }
            }
        }
    }

    if (isave / 10) % 10 != 0 {
        x04aaf(state, 0, &mut nerr);
        // m28aux.f:711: stores iw[0] = ir only on noisy ifail == 6.
        if *ifail == 6 {
            iw[0] = ir;
        }
        if (1..=3).contains(ifail) || (6..=8).contains(ifail) {
            let _ = x04baf(nerr, "");
        }
        // m28aux.f:722: noisy ifail == 7 returns without calling P01ABF.
        if *ifail == 7 {
            return Ok(());
        }
    }
    *ifail = p01abf(state, isave, *ifail, "M28BYS", 0, &[])?;
    Ok(())
}

/// `M30BYS(N, ICN, A, LICN, LENR, LENRL, IDISP, IP, IQ, W, IW, EPS, RMIN,
/// IFAIL)` (`stella/strad/m28aux.f:732-826`).
///
/// Preserves the upstream inverted clear-list check at `m28aux.f:767-770` and
/// `777-780` (`if w[j] == 0.0` instead of `w[j] != 0.0`).
///
/// # Panics
///
/// Panics if workspace slices are shorter than required for `n` or a 1-based
/// index is out of bounds.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn m30bys(
    n: i32,
    icn: &[i32],
    a: &mut [f64],
    _licn: i32,
    lenr: &[i32],
    lenrl: &[i32],
    idisp: &[i32; 2],
    ip: &[i32],
    iq: &[i32],
    w: &mut [f64],
    iw: &mut [i32],
    eps: f64,
    rmin: &mut f64,
    ifail: &mut i32,
) {
    let stab = eps <= 1.0_f64;
    *rmin = eps;
    let mut ising = 0_i32;
    *ifail = 0;
    if n == 1 {
        return;
    }
    let n_us = usize::try_from(n).expect("positive n");
    let mut kiw = 0_i32;
    for slot in &mut w[..n_us] {
        *slot = 0.0_f64;
    }
    iw[0] = idisp[0];
    for i in 2..=n {
        iw[idx(i)] = iw[idx(i - 1)] + lenr[idx(i - 1)];
    }

    for i in 1..=n {
        let istart = iw[idx(i)];
        let ifin = istart + lenr[idx(i)] - 1;
        let ilend = istart + lenrl[idx(i)] - 1;
        if istart <= ilend {
            for jj in istart..=ifin {
                let j = icn[idx(jj)];
                w[idx(j)] = a[idx(jj)];
            }
            for jj in istart..=ilend {
                let j = icn[idx(jj)];
                let mut ipivj = iw[idx(j)] + lenrl[idx(j)];
                let au = -w[idx(j)] / a[idx(ipivj)];
                // m28aux.f:767: upstream inverted condition (.NOT.(W(J).EQ.ZERO)).
                if w[idx(j)] == 0.0_f64 {
                    kiw += 1;
                    iw[n_us + idx(kiw)] = j;
                }
                w[idx(j)] = au;
                ipivj += 1;
                let jfin = iw[idx(j)] + lenr[idx(j)] - 1;
                if ipivj <= jfin {
                    for jayjay in ipivj..=jfin {
                        let jay = icn[idx(jayjay)];
                        // m28aux.f:777: upstream inverted condition.
                        if w[idx(jay)] == 0.0_f64 {
                            kiw += 1;
                            iw[n_us + idx(kiw)] = jay;
                        }
                        w[idx(jay)] += au * a[idx(jayjay)];
                    }
                }
            }
            for jj in istart..=ifin {
                let j = icn[idx(jj)];
                a[idx(jj)] = w[idx(j)];
            }
            for jay in 1..=kiw {
                let j = iw[n_us + idx(jay)];
                w[idx(j)] = 0.0_f64;
            }
            kiw = 0;
        }

        let pivpos = ilend + 1;
        if iq[idx(i)] <= 0 {
            if ising == 0 {
                ising = i;
            }
            if pivpos <= ifin && a[idx(pivpos)] != 0.0_f64 {
                *ifail = -i;
                return;
            }
            if istart <= ifin {
                for jj in istart..=ifin {
                    if icn[idx(jj)] < ising {
                        continue;
                    }
                    if a[idx(jj)] != 0.0_f64 {
                        *ifail = -i;
                        return;
                    }
                }
            }
            if pivpos <= ifin {
                a[idx(pivpos)] = 1.0_f64;
            }
            if ip[idx(i)] > 0 && i != n {
                continue;
            }
            for j in ising..=i {
                if lenr[idx(j)] - lenrl[idx(j)] == 0 {
                    continue;
                }
                let jj = iw[idx(j)] + lenrl[idx(j)];
                a[idx(jj)] = 0.0_f64;
            }
            ising = 0;
        } else {
            if pivpos > ifin || a[idx(pivpos)] == 0.0_f64 {
                *ifail = -i;
                return;
            }
            if !stab {
                continue;
            }
            let mut rowmax = 0.0_f64;
            for jj in pivpos..=ifin {
                rowmax = rowmax.max(a[idx(jj)].abs());
            }
            let ratio = a[idx(pivpos)].abs() / rowmax;
            if ratio < *rmin {
                *ifail = i;
                *rmin = ratio;
            }
        }
    }
}

/// `M28DYS(N, A, LICN, IVECT, JVECT, NZ, ICN, LENR, LENRL, LENOFF, IP, IQ,
/// IW1, IW, W1, ABORT, IDISP, IFAIL)` (`stella/strad/m28aux.f:827-930`).
///
/// # Panics
///
/// Panics if workspace slices are shorter than required for `n` or a 1-based
/// index is out of bounds.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn m28dys(
    state: &mut NagState,
    n: i32,
    a: &mut [f64],
    _licn: i32,
    ivect: &[i32],
    jvect: &[i32],
    nz: i32,
    icn: &mut [i32],
    lenr: &[i32],
    lenrl: &[i32],
    lenoff: &[i32],
    ip: &[i32],
    iq: &[i32],
    iw1: &mut [i32],
    iw: &mut [i32],
    w1: &mut f64,
    abort: bool,
    idisp: &[i32; 2],
    ifail: &mut i32,
) {
    let isave = *ifail;
    *ifail = 0;
    let mut nerr = 0_i32;
    let mut nadv = 0_i32;
    x04aaf(state, 0, &mut nerr);
    x04abf(state, 0, &mut nadv);

    let n_us = usize::try_from(n).expect("positive n");
    let blockl = lenoff[0] >= 0;
    let mut iblock = 1_i32;
    iw[0] = 1;
    iw[n_us] = idisp[0];
    for i in 1..=n {
        iw1[2 * n_us + idx(i)] = iblock;
        if ip[idx(i)] < 0 {
            iblock += 1;
        }
        let ii = ip[idx(i)].abs();
        iw1[idx(ii)] = i;
        let jj = iq[idx(i)].abs();
        iw1[n_us + idx(jj)] = i;
        if i == 1 {
            continue;
        }
        if blockl {
            iw[idx(i)] = iw[idx(i - 1)] + lenoff[idx(i - 1)];
        }
        iw[n_us + idx(i)] = iw[n_us + idx(i - 1)] + lenr[idx(i - 1)];
    }

    let idisp2 = idisp[1];
    'entry_loop: for i in 1..=nz {
        if i <= idisp2 && icn[idx(i)] < 0 {
            continue;
        }
        let mut iold = ivect[idx(i)];
        let mut jold = jvect[idx(i)];
        let mut aa = a[idx(i)];

        for _idummy in 1..=nz {
            if iold <= 0 || iold > n || jold <= 0 || jold > n {
                *ifail = 4;
                if (isave / 10) % 10 != 0 {
                    let _ = x04baf(nerr, "");
                }
                break 'entry_loop;
            }
            let inew = iw1[idx(iold)];
            let jnew = iw1[n_us + idx(jold)];
            let mut midpt = 0_i32;
            let mut found = false;
            match iw1[2 * n_us + idx(inew)].cmp(&iw1[2 * n_us + idx(jnew)]) {
                Ordering::Less => {
                    *ifail = 5;
                    if (isave / 10) % 10 != 0 {
                        let _ = x04baf(nerr, "");
                    }
                    break 'entry_loop;
                }
                Ordering::Greater => {
                    let j1 = iw[idx(inew)];
                    let j2 = j1 + lenoff[idx(inew)] - 1;
                    for m in j1..=j2 {
                        if icn[idx(m)].abs() == jnew {
                            midpt = m;
                            found = true;
                            break;
                        }
                    }
                }
                Ordering::Equal => {
                    let mut j1 = iw[n_us + idx(inew)];
                    if inew > jnew {
                        let mut j2 = j1 + lenrl[idx(inew)];
                        for _jdummy in 1..=n {
                            let m = j1.midpoint(j2);
                            let jcomp = icn[idx(m)].abs();
                            match jnew.cmp(&jcomp) {
                                Ordering::Less => j2 = m,
                                Ordering::Equal => {
                                    midpt = m;
                                    found = true;
                                    break;
                                }
                                Ordering::Greater => j1 = m,
                            }
                        }
                    } else {
                        let j2 = j1 + lenr[idx(inew)] - 1;
                        j1 += lenrl[idx(inew)];
                        for m in j1..=j2 {
                            if icn[idx(m)].abs() == jnew {
                                midpt = m;
                                found = true;
                                break;
                            }
                        }
                    }
                }
            }

            if !found {
                *ifail = 5;
                if (isave / 10) % 10 != 0 {
                    let _ = x04baf(nerr, "");
                }
                break 'entry_loop;
            }
            if icn[idx(midpt)] < 0 {
                a[idx(midpt)] += aa;
                if (isave / 100) % 100 != 0 {
                    let _ = x04baf(nadv, "");
                }
                if abort {
                    *ifail = 8;
                }
                break;
            }
            if midpt > nz || midpt <= i {
                a[idx(midpt)] = aa;
                icn[idx(midpt)] = -icn[idx(midpt)];
                break;
            }
            *w1 = a[idx(midpt)];
            a[idx(midpt)] = aa;
            aa = *w1;
            iold = ivect[idx(midpt)];
            jold = jvect[idx(midpt)];
            icn[idx(midpt)] = -icn[idx(midpt)];
        }
    }

    *w1 = 0.0_f64;
    for i in 1..=idisp2 {
        if icn[idx(i)] < 0 {
            icn[idx(i)] = -icn[idx(i)];
            *w1 = (*w1).max(a[idx(i)].abs());
        } else {
            a[idx(i)] = 0.0_f64;
        }
    }
}

/// `M28CYS(N, A, LICN, ICN, IKEEP, RHS, W, MTYPE, IDISP, RESID)`
/// (`stella/strad/m28aux.f:931-938`).
///
/// # Errors
///
/// Returns [`StellaError::UpstreamOutOfBounds`] (`#2159`) if [`m30cys`] reads
/// an out-of-bounds `icn` subscript in the forward `U` back-substitution.
///
/// # Panics
///
/// Panics if `ikeep` has length less than `5 * n` or `n < 0`.
#[allow(clippy::too_many_arguments)]
pub fn m28cys(
    n: i32,
    a: &[f64],
    licn: i32,
    icn: &[i32],
    ikeep: &mut [i32],
    rhs: &mut [f64],
    w: &mut [f64],
    mtype: i32,
    idisp: &[i32; 2],
    resid: &mut f64,
) -> Result<(), StellaError> {
    let n_us = usize::try_from(n).expect("positive n");
    let (lenr, rest) = ikeep.split_at_mut(n_us);
    let (ip, rest) = rest.split_at_mut(n_us);
    let (iq, rest) = rest.split_at_mut(n_us);
    let (lenrl, lenoff) = rest.split_at_mut(n_us);
    m30cys(
        n, icn, a, licn, lenr, lenrl, lenoff, idisp, ip, iq, rhs, w, mtype,
        resid,
    )
}

/// `M30CYS(N, ICN, A, LICN, LENR, LENRL, LENOFF, IDISP, IP, IQ, X, W, MTYPE,
/// RESID)` (`stella/strad/m28aux.f:939-1086`).
///
/// # Errors
///
/// Returns [`StellaError::UpstreamOutOfBounds`] (`#2159`) if `icn` contains a
/// column index outside `1..=n` during forward `U` back-substitution
/// (`m28aux.f:1001,1003`).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn m30cys(
    n: i32,
    icn: &[i32],
    a: &[f64],
    _licn: i32,
    lenr: &[i32],
    lenrl: &[i32],
    lenoff: &[i32],
    idisp: &[i32; 2],
    ip: &mut [i32],
    iq: &[i32],
    x: &mut [f64],
    w: &mut [f64],
    mtype: i32,
    resid: &mut f64,
) -> Result<(), StellaError> {
    *resid = 0.0_f64;
    let nobloc = lenoff[0] < 0;
    if mtype == 1 {
        let mut neg = false;
        ip[idx(n)] = -ip[idx(n)];
        for ii in 1..=n {
            let i = ip[idx(ii)].abs();
            w[idx(ii)] = x[idx(i)];
        }
        let mut lt = 1_i32;
        let mut ifirst = 1_i32;
        let mut iblock = idisp[0];
        for i in 1..=n {
            let mut wi = w[idx(i)];
            if !nobloc && lenoff[idx(i)] != 0 {
                let ltend = lt + lenoff[idx(i)] - 1;
                for jj in lt..=ltend {
                    let j = icn[idx(jj)];
                    wi -= a[idx(jj)] * w[idx(j)];
                }
                lt = ltend + 1;
            }
            if ip[idx(i)] < 0 {
                neg = true;
            }
            if lenrl[idx(i)] != 0 {
                let iend = iblock + lenrl[idx(i)] - 1;
                for jj in iblock..=iend {
                    let j = icn[idx(jj)];
                    wi += a[idx(jj)] * w[idx(j)];
                }
            }
            iblock += lenr[idx(i)];
            w[idx(i)] = wi;
            if !neg {
                continue;
            }
            let mut j1 = iblock;
            let mut ib = i;
            let mut skip_back = false;
            if iq[idx(i)] <= 0 {
                skip_back = true;
                for iii in ifirst..=i {
                    ib = i - iii + ifirst;
                    if iq[idx(ib)] > 0 {
                        skip_back = false;
                        break;
                    }
                    j1 -= lenr[idx(ib)];
                    *resid = (*resid).max(w[idx(ib)].abs());
                    w[idx(ib)] = 0.0_f64;
                }
            }
            if !skip_back {
                for iii in ifirst..=ib {
                    let ii = ib - iii + ifirst;
                    let j2 = j1 - 1;
                    j1 -= lenr[idx(ii)];
                    let jpiv = j1 + lenrl[idx(ii)];
                    let jpivp1 = jpiv + 1;
                    if j2 >= jpivp1 {
                        let mut wii = w[idx(ii)];
                        for jj in jpivp1..=j2 {
                            let j = icn[idx(jj)];
                            if j < 1 || j > n {
                                return Err(StellaError::UpstreamOutOfBounds {
                                    routine: "M30CYS",
                                    index: i64::from(j),
                                    issue: "#2159",
                                    detail: "W(ICN(JJ)) out of bounds in \
                                             forward U solve (m28aux.f:1001)"
                                        .to_string(),
                                });
                            }
                            wii -= a[idx(jj)] * w[idx(j)];
                        }
                        w[idx(ii)] = wii;
                    }
                    w[idx(ii)] /= a[idx(jpiv)];
                }
            }
            ifirst = i + 1;
            neg = false;
        }
        for ii in 1..=n {
            let i = iq[idx(ii)].abs();
            x[idx(i)] = w[idx(ii)];
        }
        ip[idx(n)] = -ip[idx(n)];
        return Ok(());
    }

    // Transpose solve (mtype != 1).
    for ii in 1..=n {
        let i = iq[idx(ii)].abs();
        w[idx(ii)] = x[idx(i)];
    }
    let mut lj1 = idisp[0];
    let mut iblock = idisp[1] + 1;
    let mut ilast = n;
    let mut iblend = iblock;
    for _numblk in 1..=n {
        if ilast == 0 {
            break;
        }
        iblock -= lenr[idx(ilast)];
        let mut ii_stop = 0_i32;
        for k in 1..=n {
            let ii = ilast - k;
            ii_stop = ii;
            if ii == 0 || ip[idx(ii)] < 0 {
                break;
            }
            iblock -= lenr[idx(ii)];
        }
        let ifirst = ii_stop + 1;
        let mut j1 = iblock;
        let mut sing_at = None;
        for i in ifirst..=ilast {
            if w[idx(i)] != 0.0_f64 {
                if iq[idx(i)] < 0 {
                    sing_at = Some(i);
                    break;
                }
                let mut j2 = j1 + lenrl[idx(i)];
                let wi = w[idx(i)] / a[idx(j2)];
                if lenr[idx(i)] - lenrl[idx(i)] != 1 {
                    j2 += 1;
                    let j3 = j1 + lenr[idx(i)] - 1;
                    for jj in j2..=j3 {
                        let j = icn[idx(jj)];
                        w[idx(j)] -= a[idx(jj)] * wi;
                    }
                }
                w[idx(i)] = wi;
            }
            j1 += lenr[idx(i)];
        }
        if let Some(i_sing) = sing_at {
            for ii in i_sing..=ilast {
                *resid = (*resid).max(w[idx(ii)].abs());
                w[idx(ii)] = 0.0_f64;
            }
        }
        let mut j1_b = iblend;
        for iback in ifirst..=ilast {
            let i = ilast - iback + ifirst;
            j1_b -= lenr[idx(i)];
            if lenrl[idx(i)] != 0 {
                let j2 = j1_b + lenrl[idx(i)] - 1;
                for jj in j1_b..=j2 {
                    let j = icn[idx(jj)];
                    w[idx(j)] += a[idx(jj)] * w[idx(i)];
                }
            }
            if !nobloc && lenoff[idx(i)] != 0 {
                let lj2 = lj1 - 1;
                lj1 -= lenoff[idx(i)];
                for jj in lj1..=lj2 {
                    let j = icn[idx(jj)];
                    w[idx(j)] -= a[idx(jj)] * w[idx(i)];
                }
            }
        }
        iblend = j1_b;
        ilast = ifirst - 1;
    }
    for ii in 1..=n {
        let i = ip[idx(ii)].abs();
        x[idx(i)] = w[idx(ii)];
    }
    Ok(())
}

/// `M28CYN(N, A, LICN, ICN, IKEEP, RHS, W, IW, MTYPE, IDISP, RESID, IFAIL)`
/// (`stella/strad/m28aux.f:1087-1094`).
///
/// The unused `IW` argument in the Fortran signature is omitted.
///
/// # Errors
///
/// Returns [`StellaError::UpstreamOutOfBounds`] (`#2159`) if [`m30cyn`] reads
/// an out-of-bounds `icn` subscript in the forward `U` back-substitution.
///
/// # Panics
///
/// Panics if `ikeep` has length less than `5 * n` or `n < 0`.
#[allow(clippy::too_many_arguments)]
pub fn m28cyn(
    n: i32,
    a: &[f64],
    licn: i32,
    icn: &[i32],
    ikeep: &mut [i32],
    rhs: &mut [f64],
    w: &mut [f64],
    mtype: i32,
    idisp: &[i32; 2],
    resid: &mut f64,
    ifail: &mut i32,
) -> Result<(), StellaError> {
    let n_us = usize::try_from(n).expect("positive n");
    let (lenr, rest) = ikeep.split_at_mut(n_us);
    let (ip, rest) = rest.split_at_mut(n_us);
    let (iq, rest) = rest.split_at_mut(n_us);
    let (lenrl, lenoff) = rest.split_at_mut(n_us);
    m30cyn(
        n, icn, a, licn, lenr, lenrl, lenoff, idisp, ip, iq, rhs, w, mtype,
        resid, ifail,
    )
}

/// `M30CYN(N, ICN, A, LICN, LENR, LENRL, LENOFF, IDISP, IP, IQ, X, W, MTYPE,
/// RESID, IFAIL)` (`stella/strad/m28aux.f:1095-1266`).
///
/// Preserves the upstream overflow guards (`1e300` / `1e135`) on `mtype == 1`
/// and the early `ifail = 13` return that leaves `ip[n-1]` negated
/// (`m28aux.f:1109,1130-1131,1146-1147,1183-1184`).
///
/// # Errors
///
/// Returns [`StellaError::UpstreamOutOfBounds`] (`#2159`) if `icn` contains a
/// column index outside `1..=n` during forward `U` back-substitution
/// (`m28aux.f:1173`).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn m30cyn(
    n: i32,
    icn: &[i32],
    a: &[f64],
    _licn: i32,
    lenr: &[i32],
    lenrl: &[i32],
    lenoff: &[i32],
    idisp: &[i32; 2],
    ip: &mut [i32],
    iq: &[i32],
    x: &mut [f64],
    w: &mut [f64],
    mtype: i32,
    resid: &mut f64,
    ifail: &mut i32,
) -> Result<(), StellaError> {
    *ifail = 0;
    *resid = 0.0_f64;
    let nobloc = lenoff[0] < 0;
    if mtype == 1 {
        let mut neg = false;
        ip[idx(n)] = -ip[idx(n)];
        for ii in 1..=n {
            let i = ip[idx(ii)].abs();
            w[idx(ii)] = x[idx(i.max(1))];
        }
        let mut lt = 1_i32;
        let mut ifirst = 1_i32;
        let mut iblock = idisp[0];
        for i in 1..=n {
            let mut wi = w[idx(i)];
            if !nobloc && lenoff[idx(i)] != 0 {
                let ltend = lt + lenoff[idx(i)] - 1;
                for jj in lt..=ltend {
                    let j = icn[idx(jj)];
                    if a[idx(jj)].abs() < 1.0_f64
                        || w[idx(j)].abs() < 1.0e300_f64 / a[idx(jj)].abs()
                    {
                        wi -= a[idx(jj)] * w[idx(j)];
                    } else {
                        // m28aux.f:1130-1131: returns with ip[n-1] negated.
                        *ifail = 13;
                        return Ok(());
                    }
                }
                lt = ltend + 1;
            }
            if ip[idx(i)] < 0 {
                neg = true;
            }
            if lenrl[idx(i)] != 0 {
                let iend = iblock + lenrl[idx(i)] - 1;
                for jj in iblock..=iend {
                    let j = icn[idx(jj)];
                    if a[idx(jj)].abs() < 1.0_f64
                        || w[idx(j)].abs() < 1.0e300_f64 / a[idx(jj)].abs()
                    {
                        wi += a[idx(jj)] * w[idx(j)];
                    } else {
                        // m28aux.f:1146-1147: returns with ip[n-1] negated.
                        *ifail = 13;
                        return Ok(());
                    }
                }
            }
            iblock += lenr[idx(i)];
            w[idx(i)] = wi;
            if !neg {
                continue;
            }
            let mut j1 = iblock;
            let mut ib = i;
            let mut skip_back = false;
            if iq[idx(i)] <= 0 {
                skip_back = true;
                for iii in ifirst..=i {
                    ib = i - iii + ifirst;
                    if iq[idx(ib)] > 0 {
                        skip_back = false;
                        break;
                    }
                    j1 -= lenr[idx(ib)];
                    *resid = (*resid).max(w[idx(ib)].abs());
                    w[idx(ib)] = 0.0_f64;
                }
            }
            if !skip_back {
                for ii in (ifirst..=ib).rev() {
                    let j2 = j1 - 1;
                    j1 -= lenr[idx(ii)];
                    let jpiv = j1 + lenrl[idx(ii)];
                    let jpivp1 = jpiv + 1;
                    if j2 >= jpivp1 {
                        let mut wii = w[idx(ii)];
                        for jj in jpivp1..=j2 {
                            let j = icn[idx(jj)];
                            if j < 1 || j > n {
                                return Err(StellaError::UpstreamOutOfBounds {
                                    routine: "M30CYN",
                                    index: i64::from(j),
                                    issue: "#2159",
                                    detail: "W(ICN(JJ)) out of bounds in \
                                             forward U solve (m28aux.f:1173)"
                                        .to_string(),
                                });
                            }
                            wii -= a[idx(jj)] * w[idx(j)];
                        }
                        w[idx(ii)] = wii;
                    }
                    if 1.0e135_f64 < a[idx(jpiv)].abs()
                        || w[idx(ii)].abs() < 1.0e135_f64 * a[idx(jpiv)].abs()
                    {
                        w[idx(ii)] /= a[idx(jpiv)];
                    } else {
                        // m28aux.f:1183-1184: returns with ip[n-1] negated.
                        *ifail = 13;
                        return Ok(());
                    }
                }
            }
            ifirst = i + 1;
            neg = false;
        }
        for ii in 1..=n {
            let i = iq[idx(ii)].abs();
            x[idx(i.max(1))] = w[idx(ii)];
        }
        ip[idx(n)] = -ip[idx(n)];
        return Ok(());
    }

    // Transpose solve (mtype != 1, no overflow guards upstream).
    for ii in 1..=n {
        let i = iq[idx(ii)].abs();
        w[idx(ii)] = x[idx(i)];
    }
    let mut lj1 = idisp[0];
    let mut iblock = idisp[1] + 1;
    let mut ilast = n;
    let mut iblend = iblock;
    for _numblk in 1..=n {
        if ilast == 0 {
            break;
        }
        iblock -= lenr[idx(ilast)];
        let mut ii_stop = 0_i32;
        for k in 1..=n {
            let ii = ilast - k;
            ii_stop = ii;
            if ii == 0 || ip[idx(ii)] < 0 {
                break;
            }
            iblock -= lenr[idx(ii)];
        }
        let ifirst = ii_stop + 1;
        let mut j1 = iblock;
        let mut sing_at = None;
        for i in ifirst..=ilast {
            if w[idx(i)] != 0.0_f64 {
                if iq[idx(i)] < 0 {
                    sing_at = Some(i);
                    break;
                }
                let mut j2 = j1 + lenrl[idx(i)];
                let wi = w[idx(i)] / a[idx(j2)];
                if lenr[idx(i)] - lenrl[idx(i)] != 1 {
                    j2 += 1;
                    let j3 = j1 + lenr[idx(i)] - 1;
                    for jj in j2..=j3 {
                        let j = icn[idx(jj)];
                        w[idx(j)] -= a[idx(jj)] * wi;
                    }
                }
                w[idx(i)] = wi;
            }
            j1 += lenr[idx(i)];
        }
        if let Some(i_sing) = sing_at {
            for ii in i_sing..=ilast {
                *resid = (*resid).max(w[idx(ii)].abs());
                w[idx(ii)] = 0.0_f64;
            }
        }
        let mut j1_b = iblend;
        for iback in ifirst..=ilast {
            let i = ilast - iback + ifirst;
            j1_b -= lenr[idx(i)];
            if lenrl[idx(i)] != 0 {
                let j2 = j1_b + lenrl[idx(i)] - 1;
                for jj in j1_b..=j2 {
                    let j = icn[idx(jj)];
                    w[idx(j)] += a[idx(jj)] * w[idx(i)];
                }
            }
            if !nobloc && lenoff[idx(i)] != 0 {
                let lj2 = lj1 - 1;
                lj1 -= lenoff[idx(i)];
                for jj in lj1..=lj2 {
                    let j = icn[idx(jj)];
                    w[idx(j)] -= a[idx(jj)] * w[idx(i)];
                }
            }
        }
        iblend = j1_b;
        ilast = ifirst - 1;
    }
    for ii in 1..=n {
        let i = ip[idx(ii)].abs();
        x[idx(i)] = w[idx(ii)];
    }
    Ok(())
}
