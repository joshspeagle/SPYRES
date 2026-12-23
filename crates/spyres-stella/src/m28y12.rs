// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust port of STELLA's `M28Y12` and `M30Y12` sparse LU factorization
//! routines (`#172`).
//!
//! Covers:
//! - `stella/strad/m28y12.f` ([`m28y12`])
//! - `stella/strad/m28aux.f:1-647` ([`m30y12`])
//!
//! Preserves upstream Harwell MA28/Y12M-hybrid behavior (Zlatev scan count
//! `NPZLAT = 3`, `UMAX = 0.9999`, drop threshold `THR`, and upstream quirks
//! tracked under `#1759`):
//! - `m28y12.f:277` (`#2160`): passes shifted `&a[idisp[0]-1..]` alongside
//!   **unshifted** `icn` to [`f01brq`].
//! - `m28aux.f:217` (`#2163`): partial-factor pack loop stops at the first row
//!   with `lenrl[i] == 0` instead of scanning all `istart..=ilast`.
//! - `m28y12.f:249-255` (`#2164`): when `lblock == false`, `idisp[7..10]`
//!   retain prior values.
//! - `m28y12.f:206` (`#2164`): duplicate-advisory check tests
//!   `(isave / 100) % 100 != 0` (two digits instead of one; `x04baf` is a
//!   no-op anyway).
//! - `m28aux.f:257-266,554,580-582` (`#2159`): omits `IRANK = IRANK - 1` when
//!   `a[ijpos] == 0.0` in blocks of size `> 1`, so `lastc[ii]` can remain
//!   negative and `NEXTC(J)` writes out of bounds in Fortran; safe Rust returns
//!   [`StellaError::UpstreamOutOfBounds`] (`#2159`).

#![allow(clippy::many_single_char_names)]

use crate::f01br::{f01brq, f01brr, f01brs, f01bry, f01brz, idx};
use crate::nag_io::{p01abf, x04aaf, x04abf, x04baf, NagState};
use crate::StellaError;

const NPZLAT: i32 = 3;
const UMAX: f64 = 0.9999_f64;

/// `M28Y12(N, NZ, A, LICN, IRN, LIRN, ICN, U, IKEEP, IW, W, LBLOCK, GROW,
/// ABORT, IDISP, IFAIL, THR)` (`stella/strad/m28y12.f:1-316`).
///
/// Sorts, deduplicates, optionally block-triangularizes via [`f01bry`],
/// factorizes diagonal blocks via [`m30y12`], permutes off-diagonal blocks
/// via [`f01brr`], and optionally estimates element growth via [`f01brq`].
///
/// `ikeep` holds Fortran `IKEEP(N, 5)` column-major (`5 * n`); `iw` holds
/// `IW(N, 8)` column-major (`8 * n`); `idisp` has length `11`.
///
/// # Errors
///
/// Returns [`StellaError::NagFailure`] when upstream calls `P01ABF` ->
/// `P01ABZ` (`STOP`), matching `ifail` hard-failure rules, or
/// [`StellaError::UpstreamOutOfBounds`] (`#2159`) when [`m30y12`] or
/// [`f01brq`] encounters an upstream out-of-bounds subscript.
///
/// # Panics
///
/// Panics if workspace slices (`ikeep`, `iw`, `w`) are shorter than required
/// for `n` or if `n` exceeds `usize` bounds.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn m28y12(
    state: &mut NagState,
    n: i32,
    nz: i32,
    a: &mut [f64],
    licn: i32,
    irn: &mut [i32],
    lirn: i32,
    icn: &mut [i32],
    u: f64,
    ikeep: &mut [i32],
    iw: &mut [i32],
    w: &mut [f64],
    lblock: bool,
    grow: bool,
    abort: [bool; 4],
    idisp: &mut [i32; 11],
    ifail: &mut i32,
    thr: f64,
) -> Result<(), StellaError> {
    let isave = *ifail;
    *ifail = 0;
    let mut nerr = 0_i32;
    let mut nadv = 0_i32;
    x04aaf(state, 0, &mut nerr);
    x04abf(state, 0, &mut nadv);
    let mut upriv = u;

    if n <= 0 {
        *ifail = 8;
        emit_m28_error(isave, *ifail, nerr);
        *ifail = p01abf(state, isave, *ifail, "M28Y12", 0, &[])?;
        return Ok(());
    }
    if nz <= 0 {
        *ifail = 9;
        emit_m28_error(isave, *ifail, nerr);
        *ifail = p01abf(state, isave, *ifail, "M28Y12", 0, &[])?;
        return Ok(());
    }
    if licn < nz {
        *ifail = 10;
        emit_m28_error(isave, *ifail, nerr);
        *ifail = p01abf(state, isave, *ifail, "M28Y12", 0, &[])?;
        return Ok(());
    }
    if lirn < nz {
        *ifail = 11;
        emit_m28_error(isave, *ifail, nerr);
        *ifail = p01abf(state, isave, *ifail, "M28Y12", 0, &[])?;
        return Ok(());
    }

    for i in 1..=nz {
        let ri = irn[idx(i)];
        let ci = icn[idx(i)];
        if ri > 0 && ri <= n && ci > 0 && ci <= n {
            continue;
        }
        if (isave / 10) % 10 != 0 {
            let _ = x04baf(nerr, "");
        }
        *ifail = 12;
    }
    if *ifail > 0 {
        *ifail = p01abf(state, isave, *ifail, "M28Y12", 0, &[])?;
        return Ok(());
    }

    let n_us = usize::try_from(n).expect("positive n");
    f01brz(n, nz, a, icn, &mut iw[..n_us], irn);
    let mut ipriv4 = iw[0];

    for i in 1..=n {
        ikeep[n_us + idx(i)] = 0;
        ikeep[idx(i)] = 0;
    }

    let mut move_cnt = 0_i32;
    let mut themax = 0.0_f64;
    let mut j1 = ipriv4;
    for i in 1..=n {
        ipriv4 = if i == n { nz + 1 } else { iw[idx(i + 1)] };
        let mut length = ipriv4 - j1;
        if length == 0 {
            continue;
        }
        let j2 = ipriv4 - 1;
        let newj1 = j1 - move_cnt;
        for jj in j1..=j2 {
            let j = icn[idx(jj)];
            themax = themax.max(a[idx(jj)].abs());
            if ikeep[n_us + idx(j)] == i {
                move_cnt += 1;
                length -= 1;
                let jay = ikeep[2 * n_us + idx(j)] + newj1;
                // m28y12.f:206: checks two digits MOD(ISAVE/100, 100).
                if (isave / 100) % 100 != 0 {
                    let _ = x04baf(nadv, "");
                }
                if abort[3] {
                    *ifail = 13;
                }
                a[idx(jay)] += a[idx(jj)];
                themax = themax.max(a[idx(jay)].abs());
            } else {
                ikeep[n_us + idx(j)] = i;
                ikeep[2 * n_us + idx(j)] = jj - move_cnt - newj1;
                if move_cnt != 0 {
                    let newpos = jj - move_cnt;
                    a[idx(newpos)] = a[idx(jj)];
                    icn[idx(newpos)] = icn[idx(jj)];
                }
            }
        }
        ikeep[idx(i)] = length;
        j1 = ipriv4;
    }
    if *ifail > 0 {
        emit_m28_error(isave, *ifail, nerr);
        *ifail = p01abf(state, isave, *ifail, "M28Y12", 0, &[])?;
        return Ok(());
    }

    let knum = nz - move_cnt;
    if lblock {
        *ifail = isave;
        let (k_lenr, k_rest) = ikeep.split_at_mut(n_us);
        let (k_ip, k_rest) = k_rest.split_at_mut(n_us);
        let (k_iq, k_rest) = k_rest.split_at_mut(n_us);
        let (_, k_lenoff) = k_rest.split_at_mut(n_us);
        let (iw1_part, iw_rest) = iw.split_at_mut(2 * n_us);
        f01bry(
            state,
            n,
            icn,
            a,
            licn,
            k_lenr,
            &mut idisp[..10],
            k_ip,
            k_iq,
            k_lenoff,
            &mut iw_rest[..5 * n_us],
            iw1_part,
            abort[0],
            ifail,
        );
        if *ifail != 0 {
            *ifail = p01abf(state, isave, *ifail, "M28Y12", 0, &[])?;
            return Ok(());
        }
    } else {
        for i in 1..=knum {
            let ii = knum - i + 1;
            let newpos = licn - i + 1;
            icn[idx(newpos)] = icn[idx(ii)];
            a[idx(newpos)] = a[idx(ii)];
        }
        idisp[0] = 1;
        idisp[1] = licn - knum + 1;
        for i in 1..=n {
            ikeep[n_us + idx(i)] = i;
            ikeep[2 * n_us + idx(i)] = i;
        }
        // m28y12.f:249-255: idisp[7..10] are left unchanged when !lblock.
        ikeep[4 * n_us] = -1;
    }

    *ifail = isave;
    {
        let (k_lenr, k_rest) = ikeep.split_at_mut(n_us);
        let (k_ip, k_rest) = k_rest.split_at_mut(n_us);
        let (k_iq, k_rest) = k_rest.split_at_mut(n_us);
        let (k_lenrl, _) = k_rest.split_at_mut(n_us);
        let (ipc, iw_rest) = iw.split_at_mut(n_us);
        let (lenc, iw_rest) = iw_rest.split_at_mut(n_us);
        let (ifirst, iw_rest) = iw_rest.split_at_mut(n_us);
        let (lastr, iw_rest) = iw_rest.split_at_mut(n_us);
        let (nextr, iw_rest) = iw_rest.split_at_mut(n_us);
        let (lastc, iw_rest) = iw_rest.split_at_mut(n_us);
        let (nextc, iptr) = iw_rest.split_at_mut(n_us);
        m30y12(
            state,
            n,
            icn,
            a,
            licn,
            k_lenr,
            k_lenrl,
            idisp,
            k_ip,
            k_iq,
            irn,
            lirn,
            lenc,
            ifirst,
            lastr,
            nextr,
            lastc,
            nextc,
            iptr,
            ipc,
            &mut upriv,
            [abort[0], abort[1], abort[2]],
            ifail,
            thr,
        )?;
    }

    idisp[5] = idisp[5].max(nz);
    idisp[6] = idisp[6].max(nz);
    if *ifail > 0 {
        *ifail = p01abf(state, isave, *ifail, "M28Y12", 0, &[])?;
        return Ok(());
    }

    let off_nz = idisp[0] - 1;
    if off_nz != 0 {
        let (_, k_rest) = ikeep.split_at_mut(n_us);
        let (k_ip, k_rest) = k_rest.split_at_mut(n_us);
        let (k_iq, k_rest) = k_rest.split_at_mut(n_us);
        let (_, k_lenoff) = k_rest.split_at_mut(n_us);
        f01brr(
            n,
            icn,
            a,
            off_nz,
            k_lenoff,
            k_ip,
            k_iq,
            &mut iw[..2 * n_us],
            irn,
        );
    }

    let i1 = idisp[0];
    let iend = licn - i1 + 1;
    if grow {
        // m28y12.f:277: passes unshifted icn with shifted a[i1-1..].
        f01brq(
            n,
            icn,
            &a[idx(i1)..],
            iend,
            &ikeep[..n_us],
            &ikeep[3 * n_us..4 * n_us],
            w,
        )?;
        w[0] += themax;
    }

    if *ifail == 0 {
        return Ok(());
    }
    emit_m28_error(isave, *ifail, nerr);
    *ifail = p01abf(state, isave, *ifail, "M28Y12", 0, &[])?;
    Ok(())
}

fn emit_m28_error(isave: i32, ifail: i32, nerr: i32) {
    if (isave / 10) % 10 == 0 {
        return;
    }
    if ifail == -1 || ifail == -2 || ifail == 13 || (8..=11).contains(&ifail) {
        let _ = x04baf(nerr, "");
    }
}

/// `M30Y12(...)` (`stella/strad/m28aux.f:1-647`): blockwise sparse LU
/// factorization with Zlatev pivot scan (`NPZLAT = 3`) and drop threshold
/// `thr`.
///
/// The unused trailing `IW` argument in the Fortran signature is omitted.
///
/// # Errors
///
/// Returns [`StellaError::UpstreamOutOfBounds`] (`#2159`) if `m28aux.f:258`
/// omits `IRANK = IRANK - 1` after a zero pivot, leaving negative `lastc[ii]`
/// at `m28aux.f:580-582`.
///
/// # Panics
///
/// Panics if workspace slices are shorter than required for `nn` or another
/// 1-based Fortran index is out of bounds.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cognitive_complexity
)]
pub fn m30y12(
    state: &mut NagState,
    nn: i32,
    icn: &mut [i32],
    a: &mut [f64],
    licn: i32,
    lenr: &mut [i32],
    lenrl: &mut [i32],
    idisp: &mut [i32; 11],
    ip: &mut [i32],
    iq: &mut [i32],
    irn: &mut [i32],
    lirn: i32,
    lenc: &mut [i32],
    ifirst: &mut [i32],
    lastr: &mut [i32],
    nextr: &mut [i32],
    lastc: &mut [i32],
    nextc: &mut [i32],
    iptr: &mut [i32],
    ipc: &mut [i32],
    u: &mut f64,
    abort: [bool; 3],
    ifail: &mut i32,
    thr: f64,
) -> Result<(), StellaError> {
    *ifail = 0;
    let mut nerr = 0_i32;
    x04aaf(state, 0, &mut nerr);

    let mut minirn = 0_i32;
    let mut minicn = idisp[0] - 1;
    let mut morei = 0_i32;
    let mut irank = nn;
    let mut irncp = 0_i32;
    let mut icncp = 0_i32;
    *u = (*u).clamp(0.0_f64, UMAX);
    let mut ibeg = idisp[0];
    let mut iactiv = idisp[1];
    let mut nzrow = licn - iactiv + 1;
    minicn += nzrow;

    let mut num = 1_i32;
    iptr[0] = iactiv;
    if nn != 1 {
        let nnm1 = nn - 1;
        for i in 1..=nnm1 {
            if ip[idx(i)] < 0 {
                num += 1;
            }
            iptr[idx(i + 1)] = iptr[idx(i)] + lenr[idx(i)];
        }
    }

    let mut aborted = false;
    let mut ilast = 0_i32;
    'block_loop: for _nblock in 1..=num {
        let istart = ilast + 1;
        let mut irows_hit = nn;
        for irows in istart..=nn {
            irows_hit = irows;
            if ip[idx(irows)] < 0 {
                break;
            }
        }
        ilast = irows_hit;
        let n = ilast - istart + 1;

        if n == 1 {
            lenrl[idx(ilast)] = 0;
            let mut ising = istart;
            if lenr[idx(ilast)] == 0 {
                irank -= 1;
                ising = -ising;
                if *ifail != -2 && *ifail != 5 {
                    *ifail = -1;
                }
                if abort[0] {
                    *ifail = 1;
                    aborted = true;
                    break 'block_loop;
                }
            } else if a[idx(iactiv)] == 0.0_f64 {
                ising = -ising;
                irank -= 1;
                iptr[idx(ilast)] = 0;
                if *ifail != 5 {
                    *ifail = -2;
                }
                if abort[1] {
                    *ifail = 2;
                    aborted = true;
                    break 'block_loop;
                }
            } else {
                a[idx(ibeg)] = a[idx(iactiv)];
                icn[idx(ibeg)] = icn[idx(iactiv)];
                iactiv += 1;
                iptr[idx(istart)] = 0;
                ibeg += 1;
                nzrow -= 1;
            }
            lastr[idx(istart)] = istart;
            lastc[idx(istart)] = ising;
            continue;
        }

        let itop = if ilast == nn {
            licn
        } else {
            iptr[idx(ilast + 1)] - 1
        };
        for i in istart..=ilast {
            lenrl[idx(i)] = 0;
            lenc[idx(i)] = 0;
        }
        if itop - iactiv >= lirn {
            minirn = itop - iactiv + 1;
            *ifail = if *ifail == 5 { 6 } else { 3 };
            aborted = true;
            break 'block_loop;
        }
        for ii in iactiv..=itop {
            let i = icn[idx(ii)];
            lenc[idx(i)] += 1;
        }
        ipc[idx(ilast)] = lirn + 1;
        let col_j1 = istart + 1;
        for jj in col_j1..=ilast {
            let j = ilast - jj + col_j1 - 1;
            ipc[idx(j)] = ipc[idx(j + 1)] - lenc[idx(j + 1)];
        }
        for indrow in istart..=ilast {
            let j1 = iptr[idx(indrow)];
            let j2 = j1 + lenr[idx(indrow)] - 1;
            if j1 <= j2 {
                for jj in j1..=j2 {
                    let j = icn[idx(jj)];
                    let ipos = ipc[idx(j)] - 1;
                    irn[idx(ipos)] = indrow;
                    ipc[idx(j)] = ipos;
                }
            }
        }
        let mut dispc = ipc[idx(istart)];
        let mut nzcol = lirn - dispc + 1;
        minirn = minirn.max(nzcol);
        let mut nzmin = 1_i32;
        for inz in 1..=n {
            ifirst[idx(inz)] = 0;
        }
        for ii in istart..=ilast {
            let i = ilast - ii + istart;
            let nz = lenr[idx(i)];
            if nz == 0 {
                iptr[idx(i)] = 0;
                lastr[idx(i)] = 0;
                continue;
            }
            let isw = ifirst[idx(nz)];
            ifirst[idx(nz)] = i;
            if isw <= 0 {
                nextr[idx(i)] = 0;
                lastr[idx(i)] = isw;
            } else {
                nextr[idx(i)] = isw;
                lastr[idx(i)] = lastr[idx(isw)];
                lastr[idx(isw)] = i;
            }
        }

        'pivot_loop: for pivot in istart..=ilast {
            let nscan = NPZLAT.min(ilast + 1 - pivot);
            let nz2 = nzmin;
            let n8 = i64::from(n);
            let mut jcost = n8 * n8;
            let mut ijpos = 0_i32;
            let mut ipiv = 0_i32;
            let mut jpiv = 0_i32;
            let mut found_pivot = false;

            for l in 1..=2_i32 {
                let mut ll = l;
                let mut iscan = 0_i32;
                let mut nz = nz2;
                while iscan < nscan && nz <= n {
                    let mut ijfird = ifirst[idx(nz)];
                    if ijfird > 0 {
                        ll = 2;
                        while iscan < nscan && ijfird != 0 {
                            iscan += 1;
                            let i = ijfird;
                            ijfird = nextr[idx(i)];
                            let mut rmax = 0.0_f64;
                            let j1 = iptr[idx(i)] + lenrl[idx(i)];
                            if iscan == 1 {
                                ijpos = j1;
                                ipiv = i;
                                jpiv = icn[idx(j1)];
                            }
                            let j2 = iptr[idx(i)] + lenr[idx(i)] - 1;
                            for jj in j1..=j2 {
                                rmax = rmax.max(a[idx(jj)].abs());
                            }
                            let au = rmax * *u;
                            for jj in j1..=j2 {
                                if a[idx(jj)].abs() > au || l != 1 {
                                    let j = icn[idx(jj)];
                                    let kcost = i64::from(nz - 1)
                                        * i64::from(lenc[idx(j)] - 1);
                                    if kcost < jcost
                                        || (kcost == jcost
                                            && a[idx(jj)].abs()
                                                > a[idx(ijpos)].abs())
                                    {
                                        jcost = kcost;
                                        ijpos = jj;
                                        ipiv = i;
                                        jpiv = j;
                                    }
                                }
                            }
                        }
                    } else if ll == 1 && ijfird == 0 {
                        nzmin = nz + 1;
                    }
                    nz += 1;
                }
                if iscan == nscan {
                    found_pivot = true;
                    break;
                }
                irank -= 1;
            }

            if !found_pivot {
                // m28aux.f:209-255: structurally singular block tail.
                if *ifail != -2 && *ifail != 5 {
                    *ifail = -1;
                }
                irank = irank - ilast + pivot + 1;
                if abort[0] {
                    *ifail = 1;
                    aborted = true;
                    break 'block_loop;
                }
                let mut k = pivot - 1;
                let mut i = istart;
                // m28aux.f:217: stops at first row with lenrl[i] == 0.
                while i <= ilast && lenrl[idx(i)] != 0 {
                    if lastr[idx(i)] == 0 {
                        k += 1;
                        lastr[idx(i)] = k;
                        if lenrl[idx(i)] != 0 {
                            minicn = minicn
                                .max(nzrow + ibeg - 1 + morei + lenrl[idx(i)]);
                            if iactiv - ibeg < lenrl[idx(i)] {
                                f01brs(
                                    a,
                                    icn,
                                    &mut iptr[idx(istart)..],
                                    n,
                                    &mut iactiv,
                                    itop,
                                    true,
                                    &mut icncp,
                                );
                                if iactiv - ibeg < lenrl[idx(i)] {
                                    morei = morei + ibeg - idisp[0];
                                    ibeg = idisp[0];
                                    *ifail = 5;
                                    if abort[2] {
                                        aborted = true;
                                        break 'block_loop;
                                    }
                                }
                            }
                            let j1 = iptr[idx(i)];
                            let j2 = j1 + lenrl[idx(i)] - 1;
                            iptr[idx(i)] = 0;
                            for jj in j1..=j2 {
                                a[idx(ibeg)] = a[idx(jj)];
                                icn[idx(ibeg)] = icn[idx(jj)];
                                icn[idx(jj)] = 0;
                                ibeg += 1;
                            }
                            nzrow -= lenrl[idx(i)];
                        }
                    }
                    i += 1;
                }
                let mut kc = pivot - 1;
                for ic in istart..=ilast {
                    if lastc[idx(ic)] == 0 {
                        kc += 1;
                        lastc[idx(ic)] = -kc;
                        if kc == ilast {
                            break 'pivot_loop;
                        }
                    }
                }
            }

            // Label 820: apply pivot step.
            let mut ising = pivot;
            if a[idx(ijpos)] == 0.0_f64 {
                idisp[10] = ip[idx(ipiv)];
                ising = -ising;
                if *ifail != 5 {
                    *ifail = -2;
                }
                if abort[1] {
                    *ifail = 2;
                    aborted = true;
                    break 'block_loop;
                }
            }

            let mut oldpiv = iptr[idx(ipiv)] + lenrl[idx(ipiv)];
            let mut oldend = iptr[idx(ipiv)] + lenr[idx(ipiv)] - 1;
            let i1_col = ipc[idx(jpiv)];
            let i2_col = i1_col + lenc[idx(jpiv)] - 1;
            for ii in i1_col..=i2_col {
                let i = irn[idx(ii)];
                let lr = lastr[idx(i)];
                let nr = nextr[idx(i)];
                if nr != 0 {
                    lastr[idx(nr)] = lr;
                }
                if lr > 0 {
                    nextr[idx(lr)] = nr;
                } else {
                    let nz = lenr[idx(i)] - lenrl[idx(i)];
                    ifirst[idx(nz)] = nr;
                }
            }
            lastc[idx(jpiv)] = ising;
            lastr[idx(ipiv)] = pivot;
            if oldpiv != ijpos {
                let au = a[idx(oldpiv)];
                a[idx(oldpiv)] = a[idx(ijpos)];
                a[idx(ijpos)] = au;
                icn[idx(ijpos)] = icn[idx(oldpiv)];
                icn[idx(oldpiv)] = jpiv;
            }
            minicn = minicn.max(nzrow + ibeg - 1 + morei + lenr[idx(ipiv)]);
            if iactiv - ibeg < lenr[idx(ipiv)] {
                f01brs(
                    a,
                    icn,
                    &mut iptr[idx(istart)..],
                    n,
                    &mut iactiv,
                    itop,
                    true,
                    &mut icncp,
                );
                oldpiv = iptr[idx(ipiv)] + lenrl[idx(ipiv)];
                oldend = iptr[idx(ipiv)] + lenr[idx(ipiv)] - 1;
                if iactiv - ibeg < lenr[idx(ipiv)] {
                    morei = morei + ibeg - idisp[0];
                    ibeg = idisp[0];
                    *ifail = 5;
                    if abort[2] {
                        aborted = true;
                        break 'block_loop;
                    }
                    if iactiv - ibeg < lenr[idx(ipiv)] {
                        *ifail = 4;
                        aborted = true;
                        break 'block_loop;
                    }
                }
            }

            ijpos = 0;
            let j1_piv = iptr[idx(ipiv)];
            for jj in j1_piv..=oldend {
                a[idx(ibeg)] = a[idx(jj)];
                icn[idx(ibeg)] = icn[idx(jj)];
                if ijpos == 0 {
                    if icn[idx(jj)] == jpiv {
                        ijpos = ibeg;
                    }
                    icn[idx(jj)] = 0;
                } else {
                    let k = ibeg - ijpos;
                    let j = icn[idx(jj)];
                    icn[idx(jj)] = iq[idx(j)];
                    iq[idx(j)] = -k;
                }
                ibeg += 1;
            }
            let mut ijp1 = ijpos + 1;
            let mut pivend = ibeg - 1;
            let lenpiv = pivend - ijpos;
            nzrow = nzrow - lenrl[idx(ipiv)] - 1;
            iptr[idx(ipiv)] = if lenpiv == 0 { 0 } else { oldpiv + 1 };

            for jj in ijpos..=pivend {
                let j = icn[idx(jj)];
                let i1 = ipc[idx(j)];
                lenc[idx(j)] -= 1;
                let i2 = ipc[idx(j)] + lenc[idx(j)] - 1;
                if i2 >= i1 {
                    for ii in i1..=i2 {
                        if irn[idx(ii)] == ipiv {
                            irn[idx(ii)] = irn[idx(i2 + 1)];
                            break;
                        }
                    }
                }
                irn[idx(i2 + 1)] = 0;
            }
            nzcol = nzcol - lenpiv - 1;
            let nzpc = lenc[idx(jpiv)];
            if nzpc != 0 {
                for iii in 1..=nzpc {
                    let ii = ipc[idx(jpiv)] + iii - 1;
                    let i = irn[idx(ii)];
                    let j1 = iptr[idx(i)] + lenrl[idx(i)];
                    let mut iend = iptr[idx(i)] + lenr[idx(i)] - 1;
                    let mut jj = j1;
                    // m28aux.f:363 checks icn[jj] before jj <= iend.
                    while jj <= iend && icn[idx(jj)] != jpiv {
                        jj += 1;
                    }
                    let mut au = 0.0_f64;
                    if jj <= iend {
                        au = if a[idx(ijpos)] == 0.0_f64 {
                            0.0_f64
                        } else {
                            -a[idx(jj)] / a[idx(ijpos)]
                        };
                        a[idx(jj)] = a[idx(j1)];
                        a[idx(j1)] = au;
                        icn[idx(jj)] = icn[idx(j1)];
                        icn[idx(j1)] = jpiv;
                        lenrl[idx(i)] += 1;
                    }
                    if lenpiv == 0 {
                        continue;
                    }
                    let rowi = j1 + 1;
                    let mut iop = 0_i32;
                    if rowi <= iend {
                        for jjr in rowi..=iend {
                            let j = icn[idx(jjr)];
                            if iq[idx(j)] > 0 {
                                continue;
                            }
                            iop += 1;
                            let pivrow = ijpos - iq[idx(j)];
                            a[idx(jjr)] += au * a[idx(pivrow)];
                            icn[idx(pivrow)] = -icn[idx(pivrow)];
                        }
                    }
                    let mut ifill = lenpiv - iop;
                    for jjp in ijp1..=pivend {
                        let j = icn[idx(jjp)];
                        if j < 0 {
                            continue;
                        }
                        if (au * a[idx(jjp)]).abs() < thr {
                            icn[idx(jjp)] = -j;
                            ifill -= 1;
                        }
                    }
                    if ifill != 0 {
                        minicn = minicn.max(
                            morei + ibeg - 1 + nzrow + ifill + lenr[idx(i)],
                        );
                        let mut broke_jdiff = None;
                        for jdiff in 1..=ifill {
                            let jnpos = iend + jdiff;
                            if jnpos > licn || icn[idx(jnpos)] != 0 {
                                broke_jdiff = Some(jdiff);
                                break;
                            }
                        }
                        if let Some(jdiff) = broke_jdiff {
                            let jmore = ifill - jdiff + 1;
                            let mut i1 = iptr[idx(i)];
                            let mut jnpos = i1 - jmore;
                            for jd in 1..=jmore {
                                let cand = i1 - jd;
                                if cand < iactiv {
                                    jnpos = i1 - jmore;
                                    break;
                                }
                                if icn[idx(cand)] != 0 {
                                    jnpos = iactiv - lenr[idx(i)] - ifill;
                                    break;
                                }
                            }
                            if jnpos < ibeg {
                                f01brs(
                                    a,
                                    icn,
                                    &mut iptr[idx(istart)..],
                                    n,
                                    &mut iactiv,
                                    itop,
                                    true,
                                    &mut icncp,
                                );
                                i1 = iptr[idx(i)];
                                iend = i1 + lenr[idx(i)] - 1;
                                jnpos = iactiv - lenr[idx(i)] - ifill;
                                if jnpos < ibeg {
                                    morei =
                                        morei + ibeg - idisp[0] - lenpiv - 1;
                                    *ifail = 5;
                                    if abort[2] {
                                        aborted = true;
                                        break 'block_loop;
                                    }
                                    ibeg = idisp[0];
                                    icn[idx(ibeg)] = jpiv;
                                    a[idx(ibeg)] = a[idx(ijpos)];
                                    ijpos = ibeg;
                                    for jjp in ijp1..=pivend {
                                        ibeg += 1;
                                        a[idx(ibeg)] = a[idx(jjp)];
                                        icn[idx(ibeg)] = icn[idx(jjp)];
                                    }
                                    ijp1 = ijpos + 1;
                                    pivend = ibeg;
                                    ibeg += 1;
                                    if jnpos < ibeg {
                                        *ifail = 4;
                                        aborted = true;
                                        break 'block_loop;
                                    }
                                }
                            }
                            iactiv = iactiv.min(jnpos);
                            iptr[idx(i)] = jnpos;
                            for jjc in i1..=iend {
                                a[idx(jnpos)] = a[idx(jjc)];
                                icn[idx(jnpos)] = icn[idx(jjc)];
                                jnpos += 1;
                                icn[idx(jjc)] = 0;
                            }
                            iend = jnpos;
                        } else {
                            iend += 1;
                        }
                    }

                    nzrow += ifill;
                    for jjp in ijp1..=pivend {
                        let j = icn[idx(jjp)];
                        if j <= 0 {
                            icn[idx(jjp)] = -j;
                            continue;
                        }
                        a[idx(iend)] = au * a[idx(jjp)];
                        icn[idx(iend)] = j;
                        iend += 1;
                        minirn = minirn.max(nzcol + lenc[idx(j)] + 1);
                        let mut jend = ipc[idx(j)] + lenc[idx(j)];
                        let mut jroom = nzpc - iii + 1 + lenc[idx(j)];
                        if jend > lirn || irn[idx(lirn.min(jend))] != 0 {
                            if jroom >= dispc {
                                f01brs(
                                    a,
                                    irn,
                                    &mut ipc[idx(istart)..],
                                    n,
                                    &mut dispc,
                                    lirn,
                                    false,
                                    &mut irncp,
                                );
                                if jroom >= dispc {
                                    jroom = dispc - 1;
                                    if jroom < lenc[idx(j)] + 1 {
                                        *ifail =
                                            if *ifail == 5 { 6 } else { 3 };
                                        aborted = true;
                                        break 'block_loop;
                                    }
                                }
                            }
                            let jbeg = ipc[idx(j)];
                            let jend_copy = ipc[idx(j)] + lenc[idx(j)] - 1;
                            let jzero = dispc - 1;
                            dispc -= jroom;
                            let mut idispc = dispc;
                            for iic in jbeg..=jend_copy {
                                irn[idx(idispc)] = irn[idx(iic)];
                                irn[idx(iic)] = 0;
                                idispc += 1;
                            }
                            ipc[idx(j)] = dispc;
                            jend = idispc;
                            for iiz in jend..=jzero {
                                irn[idx(iiz)] = 0;
                            }
                        }
                        irn[idx(jend)] = i;
                        nzcol += 1;
                        lenc[idx(j)] += 1;
                    }
                    lenr[idx(i)] += ifill;
                }

                let i1 = ipc[idx(jpiv)];
                let i2 = ipc[idx(jpiv)] + lenc[idx(jpiv)] - 1;
                nzcol -= lenc[idx(jpiv)];
                for ii in i1..=i2 {
                    let i = irn[idx(ii)];
                    irn[idx(ii)] = 0;
                    let nz = lenr[idx(i)] - lenrl[idx(i)];
                    if nz == 0 {
                        lastr[idx(i)] = 0;
                        continue;
                    }
                    let ifir = ifirst[idx(nz)];
                    ifirst[idx(nz)] = i;
                    if ifir != 0 {
                        lastr[idx(i)] = lastr[idx(ifir)];
                        nextr[idx(i)] = ifir;
                        lastr[idx(ifir)] = i;
                    } else {
                        lastr[idx(i)] = 0;
                        nextr[idx(i)] = 0;
                        nzmin = nzmin.min(nz);
                    }
                }
            }

            ipc[idx(jpiv)] = 0;
            if lenpiv != 0 {
                nzrow -= lenpiv;
                let jval0 = ijp1;
                let jzer0 = iptr[idx(ipiv)];
                iptr[idx(ipiv)] = 0;
                for off in 0..lenpiv {
                    let j = icn[idx(jval0 + off)];
                    iq[idx(j)] = icn[idx(jzer0 + off)];
                    icn[idx(jzer0 + off)] = 0;
                }
            }
        }

        if ilast != nn {
            iactiv = iptr[idx(ilast + 1)];
        }
    }

    if aborted {
        idisp[1] = iactiv;
    } else {
        if irank != nn {
            for i in 1..=nn {
                if lastc[idx(i)] <= 0 {
                    let ising = -lastc[idx(i)];
                    iq[idx(ising)] = -iq[idx(ising)];
                    lastc[idx(i)] = ising;
                }
            }
        }
        let istart = idisp[0];
        let iend = ibeg - 1;
        for jj in istart..=iend {
            let jold = icn[idx(jj)];
            icn[idx(jj)] = lastc[idx(jold)];
        }
        for ii in 1..=nn {
            let i = lastr[idx(ii)];
            nextr[idx(i)] = lenr[idx(ii)];
            nextc[idx(i)] = lenrl[idx(ii)];
        }
        for i in 1..=nn {
            lenrl[idx(i)] = nextc[idx(i)];
            lenr[idx(i)] = nextr[idx(i)];
        }
        for ii in 1..=nn {
            let i = lastr[idx(ii)];
            let j = lastc[idx(ii)];
            nextr[idx(i)] = ip[idx(ii)].abs();
            if j < 1 {
                return Err(StellaError::UpstreamOutOfBounds {
                    routine: "M30Y12",
                    index: i64::from(j),
                    issue: "#2159",
                    detail: "NEXTC(J) negative subscript after zero pivot \
                             (m28aux.f:258,580-582)"
                        .to_string(),
                });
            }
            nextc[idx(j)] = iq[idx(ii)].abs();
        }
        for i in 1..=nn {
            if ip[idx(i)] < 0 {
                nextr[idx(i)] = -nextr[idx(i)];
            }
            ip[idx(i)] = nextr[idx(i)];
            if iq[idx(i)] < 0 {
                nextc[idx(i)] = -nextc[idx(i)];
            }
            iq[idx(i)] = nextc[idx(i)];
        }
        ip[idx(nn)] = ip[idx(nn)].abs();
        idisp[1] = iend;
    }

    idisp[2] = irncp;
    idisp[3] = icncp;
    idisp[4] = irank;
    idisp[5] = minirn;
    idisp[6] = minicn;
    Ok(())
}
