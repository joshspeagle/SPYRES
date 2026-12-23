// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust port of STELLA's Harwell/NAG `F01BR*` sparse-matrix helpers
//! (`#172`).
//!
//! Covers the 9 called files under `stella/strad/` (`f01brtt.f` is uncalled and
//! excluded):
//! - `f01brqt.f` ([`f01brq`]): growth-factor estimate (MC24A)
//! - `f01brrt.f` ([`f01brr`]): in-place `P*A*Q` sparse permutation (MC22A)
//! - `f01brst.f` ([`f01brs`]): in-place garbage collection/compression (MA30D)
//! - `f01brut.f` ([`f01bru`]): Tarjan block lower triangularization (MC13E)
//! - `f01brvt.f` ([`f01brv`]): workspace wrapper for [`f01bru`] (MC13D)
//! - `f01brwt.f` ([`f01brw`]): maximum transversal / zero-free diagonal (MC21B)
//! - `f01brxt.f` ([`f01brx`]): workspace wrapper for [`f01brw`] (MC21A)
//! - `f01bryt.f` ([`f01bry`]): block lower triangular reorder (MC23A)
//! - `f01brzt.f` ([`f01brz`]): in-place sparse sort by index array (MC20A)
//!
//! All indices passed in `icn`, `ip`, `iq`, `lenr`, `idisp`, and related
//! arrays follow upstream Fortran 1-based conventions so results match MESASDK
//! `gfortran -fno-automatic` bit-for-bit.

#![allow(clippy::many_single_char_names)]

use crate::nag_io::{x04aaf, x04baf, NagState};
use crate::StellaError;

#[inline]
pub(crate) fn idx(one_based: i32) -> usize {
    usize::try_from(one_based - 1).expect("1-based Fortran index out of range")
}

/// `F01BRQ(N, ICN, A, LICN, LENR, LENRL, W)` (`stella/strad/f01brqt.f:1-58`).
///
/// Estimates element growth during Gaussian elimination as
/// `AMAXL * AMAXU` stored in `w[0]`, where `AMAXL` is the maximum row 1-norm
/// of `L` and `AMAXU` is the maximum column max-norm of strictly upper `U`.
///
/// # Errors
///
/// Returns [`StellaError::UpstreamOutOfBounds`] (`#2159`) if `icn` contains a
/// column index outside `1..=n` (for example after upstream `m28aux.f:258`
/// omits `IRANK = IRANK - 1` on a zero pivot with `abort[1] = false`).
///
/// # Panics
///
/// Panics if `n < 0` overflows `usize` or any other 1-based Fortran index is
/// out of bounds.
pub fn f01brq(
    n: i32,
    icn: &[i32],
    a: &[f64],
    _licn: i32,
    lenr: &[i32],
    lenrl: &[i32],
    w: &mut [f64],
) -> Result<(), StellaError> {
    let mut amaxl = 0.0_f64;
    let n_us = usize::try_from(n.max(0)).expect("non-negative n");
    for slot in &mut w[..n_us] {
        *slot = 0.0_f64;
    }
    let mut j0 = 1_i32;
    for i in 1..=n {
        let len_i = lenr[idx(i)];
        if len_i == 0 {
            continue;
        }
        let j2 = j0 + len_i - 1;
        let lenl_i = lenrl[idx(i)];
        if lenl_i != 0 {
            let j1 = j0 + lenl_i - 1;
            let mut wrowl = 0.0_f64;
            for jj in j0..=j1 {
                wrowl += a[idx(jj)].abs();
            }
            amaxl = amaxl.max(wrowl);
            j0 = j1 + 1;
        }
        j0 += 1;
        if j0 <= j2 {
            for jj in j0..=j2 {
                let j = icn[idx(jj)];
                if j < 1 || j > n {
                    return Err(StellaError::UpstreamOutOfBounds {
                        routine: "F01BRQ",
                        index: i64::from(j),
                        issue: "#2159",
                        detail: "W(ICN(JJ)) out of bounds (f01brqt.f:45-46)"
                            .to_string(),
                    });
                }
                w[idx(j)] = a[idx(jj)].abs().max(w[idx(j)]);
            }
        }
        j0 = j2 + 1;
    }
    let mut amaxu = 0.0_f64;
    for &val in &w[..n_us] {
        amaxu = amaxu.max(val);
    }
    w[0] = amaxl * amaxu;
    Ok(())
}

/// `F01BRR(N, ICN, A, NZ, LENROW, IP, IQ, IW, IW1)`
/// (`stella/strad/f01brrt.f:1-95`).
///
/// Replaces sparse matrix `A` (row-ordered in `a[..nz]`, `icn[..nz]`,
/// `lenrow[..n]`) by `P * A * Q` in place. `iw` holds Fortran `IW(N, 2)` in
/// column-major layout (`iw[..n]` and `iw[n..2*n]`).
///
/// # Panics
///
/// Panics if a 1-based Fortran index is out of bounds or workspace slices are
/// shorter than required.
#[allow(clippy::too_many_arguments)]
pub fn f01brr(
    n: i32,
    icn: &mut [i32],
    a: &mut [f64],
    nz: i32,
    lenrow: &mut [i32],
    ip: &[i32],
    iq: &[i32],
    iw: &mut [i32],
    iw1: &mut [i32],
) {
    if nz <= 0 || n <= 0 {
        return;
    }
    let n_us = usize::try_from(n).expect("positive n");
    let (iw_col1, iw_col2) = iw.split_at_mut(n_us);

    iw_col1[0] = 1;
    iw_col2[0] = lenrow[0];
    for i in 2..=n {
        iw_col1[idx(i)] = iw_col1[idx(i - 1)] + lenrow[idx(i - 1)];
        iw_col2[idx(i)] = lenrow[idx(i)];
    }

    let mut jj = 1_i32;
    for i in 1..=n {
        let iold = ip[idx(i)].abs();
        let length = iw_col2[idx(iold)];
        lenrow[idx(i)] = length;
        if length == 0 {
            continue;
        }
        iw_col1[idx(iold)] -= jj;
        let j2 = jj + length - 1;
        for j in jj..=j2 {
            iw1[idx(j)] = iold;
        }
        jj = j2 + 1;
    }

    for i in 1..=n {
        let iold = iq[idx(i)].abs();
        iw_col2[idx(iold)] = i;
    }

    for i in 1..=nz {
        let mut iold = iw1[idx(i)];
        if iold == 0 {
            continue;
        }
        let mut ipos = i;
        let jval = icn[idx(i)];
        if iw_col1[idx(iold)] != 0 {
            let aval = a[idx(i)];
            for _ichain in 1..=nz {
                let newpos = ipos + iw_col1[idx(iold)];
                if newpos == i {
                    break;
                }
                a[idx(ipos)] = a[idx(newpos)];
                let jnum = icn[idx(newpos)];
                icn[idx(ipos)] = iw_col2[idx(jnum)];
                ipos = newpos;
                iold = iw1[idx(ipos)];
                iw1[idx(ipos)] = 0;
            }
            a[idx(ipos)] = aval;
        }
        icn[idx(ipos)] = iw_col2[idx(jval)];
    }
}

/// `F01BRS(A, ICN, IPTR, N, IACTIV, ITOP, REALS, IUP)`
/// (`stella/strad/f01brst.f:1-56`).
///
/// Compresses live entries in `icn[iactiv-1..itop]` (and `a` when
/// `reals == true`) toward `itop`, updating `iptr`, `iactiv`, and `iup`.
#[allow(clippy::too_many_arguments)]
pub fn f01brs(
    a: &mut [f64],
    icn: &mut [i32],
    iptr: &mut [i32],
    n: i32,
    iactiv: &mut i32,
    itop: i32,
    reals: bool,
    iup: &mut i32,
) {
    *iup += 1;
    let act0 = *iactiv;
    for j in 1..=n {
        let k = iptr[idx(j)];
        if k < act0 {
            continue;
        }
        iptr[idx(j)] = icn[idx(k)];
        icn[idx(k)] = -j;
    }
    let mut kn = itop + 1;
    let kl = itop - act0 + 1;
    if kl > 0 {
        for k in 1..=kl {
            let jpos = itop - k + 1;
            if icn[idx(jpos)] == 0 {
                continue;
            }
            kn -= 1;
            if reals {
                a[idx(kn)] = a[idx(jpos)];
            }
            if icn[idx(jpos)] < 0 {
                let j = -icn[idx(jpos)];
                icn[idx(jpos)] = iptr[idx(j)];
                iptr[idx(j)] = kn;
            }
            icn[idx(kn)] = icn[idx(jpos)];
        }
    }
    *iactiv = kn;
}

/// `F01BRU(N, ICN, LICN, IP, LENR, ARP, IB, NUM, LOWL, NUMB, PREV)`
/// (`stella/strad/f01brut.f:1-134`).
///
/// Computes a symmetric permutation placing a sparse matrix into block lower
/// triangular form via Tarjan's strongly connected components algorithm.
#[allow(clippy::too_many_arguments)]
pub fn f01bru(
    n: i32,
    icn: &[i32],
    _licn: i32,
    ip: &[i32],
    lenr: &[i32],
    arp: &mut [i32],
    ib: &mut [i32],
    num: &mut i32,
    lowl: &mut [i32],
    numb: &mut [i32],
    prev: &mut [i32],
) {
    let mut icnt = 0_i32;
    *num = 0;
    let nnm1 = n + n - 1;

    for j in 1..=n {
        numb[idx(j)] = 0;
        arp[idx(j)] = lenr[idx(j)] - 1;
    }

    'isn_loop: for isn in 1..=n {
        if numb[idx(isn)] != 0 {
            continue;
        }
        let mut iv = isn;
        let mut ist = 1_i32;
        lowl[idx(iv)] = 1;
        numb[idx(iv)] = 1;
        ib[idx(n)] = iv;

        for _dummy in 1..=nnm1 {
            let mut i1 = arp[idx(iv)];
            let mut pushed = false;
            if i1 >= 0 {
                let i2 = ip[idx(iv)] + lenr[idx(iv)] - 1;
                i1 = i2 - i1;
                for ii in i1..=i2 {
                    let iw = icn[idx(ii)];
                    if numb[idx(iw)] == 0 {
                        arp[idx(iv)] = i2 - ii - 1;
                        prev[idx(iw)] = iv;
                        iv = iw;
                        ist += 1;
                        lowl[idx(iv)] = ist;
                        numb[idx(iv)] = ist;
                        let k = n + 1 - ist;
                        ib[idx(k)] = iv;
                        pushed = true;
                        break;
                    }
                    lowl[idx(iv)] = lowl[idx(iv)].min(lowl[idx(iw)]);
                }
                if !pushed {
                    arp[idx(iv)] = -1;
                }
            }
            if pushed {
                continue;
            }
            // Label 60: check if node iv is the root of a block.
            if lowl[idx(iv)] >= numb[idx(iv)] {
                *num += 1;
                let ist1 = n + 1 - ist;
                let lcnt = icnt + 1;
                let mut stp_exit = n;
                for stp in ist1..=n {
                    let iw = ib[idx(stp)];
                    lowl[idx(iw)] = n + 1;
                    icnt += 1;
                    numb[idx(iw)] = icnt;
                    stp_exit = stp;
                    if iw == iv {
                        break;
                    }
                }
                ist = n - stp_exit;
                ib[idx(*num)] = lcnt;
                if ist == 0 {
                    if icnt < n {
                        break;
                    }
                    break 'isn_loop;
                }
            }
            // Label 120: backtrack to previous node on path.
            let iw = iv;
            iv = prev[idx(iv)];
            lowl[idx(iv)] = lowl[idx(iv)].min(lowl[idx(iw)]);
        }
    }

    for i in 1..=n {
        let ii = numb[idx(i)];
        arp[idx(ii)] = i;
    }
}

/// `F01BRV(N, ICN, LICN, IP, LENR, IOR, IB, NUM, IW)`
/// (`stella/strad/f01brvt.f:1-18`).
///
/// Convenience wrapper over [`f01bru`]; `iw` holds Fortran `IW(N, 3)`
/// column-major (`lowl`, `numb`, `prev`).
///
/// # Panics
///
/// Panics if `iw` has length less than `3 * n` or a 1-based index is invalid.
#[allow(clippy::too_many_arguments)]
pub fn f01brv(
    n: i32,
    icn: &[i32],
    licn: i32,
    ip: &[i32],
    lenr: &[i32],
    ior: &mut [i32],
    ib: &mut [i32],
    num: &mut i32,
    iw: &mut [i32],
) {
    let n_us = usize::try_from(n.max(0)).expect("non-negative n");
    let (lowl, rest) = iw.split_at_mut(n_us);
    let (numb, prev) = rest.split_at_mut(n_us);
    f01bru(n, icn, licn, ip, lenr, ior, ib, num, lowl, numb, prev);
}

/// `F01BRW(N, ICN, LICN, IP, LENR, IPERM, NUMNZ, PR, PREORD, ARP, CV, OUT, NP1)`
/// (`stella/strad/f01brwt.f:1-147`).
///
/// Finds a maximum-cardinality row permutation placing non-zeros on the
/// diagonal.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn f01brw(
    n: i32,
    icn: &[i32],
    _licn: i32,
    ip: &[i32],
    lenr: &[i32],
    iperm: &mut [i32],
    numnz: &mut i32,
    pr: &mut [i32],
    preord: &mut [i32],
    arp: &mut [i32],
    cv: &mut [i32],
    out: &mut [i32],
    np1: i32,
) {
    for i in 1..=n {
        arp[idx(i)] = lenr[idx(i)] - 1;
        cv[idx(i)] = 0;
        iperm[idx(i)] = 0;
    }
    cv[idx(np1)] = 0;
    *numnz = 0;

    for i in 1..=n {
        let irow = lenr[idx(i)] + 1;
        pr[idx(i)] = cv[idx(irow)];
        cv[idx(irow)] = i;
    }
    let mut num = 1_i32;
    for i in 1..=np1 {
        let mut iptr = cv[idx(i)];
        for _j in 1..=n {
            if iptr == 0 {
                break;
            }
            preord[idx(num)] = iptr;
            num += 1;
            iptr = pr[idx(iptr)];
        }
        cv[idx(i)] = 0;
    }

    'jord_loop: for jord in 1..=n {
        let mut j = preord[idx(jord)];
        pr[idx(j)] = -1;
        let mut assigned_i = 0_i32;
        let mut assigned_ii = 0_i32;
        let mut assigned_in2 = 0_i32;
        'k_loop: for _k in 1..=jord {
            let mut in1 = arp[idx(j)];
            if in1 >= 0 {
                let in2 = ip[idx(j)] + lenr[idx(j)] - 1;
                in1 = in2 - in1;
                for ii in in1..=in2 {
                    let i = icn[idx(ii)];
                    if iperm[idx(i)] == 0 {
                        assigned_i = i;
                        assigned_ii = ii;
                        assigned_in2 = in2;
                        break 'k_loop;
                    }
                }
                arp[idx(j)] = -1;
            }
            out[idx(j)] = lenr[idx(j)] - 1;
            for _kk in 1..=jord {
                let mut inner_in1 = out[idx(j)];
                let mut extended = false;
                if inner_in1 >= 0 {
                    let in2 = ip[idx(j)] + lenr[idx(j)] - 1;
                    inner_in1 = in2 - inner_in1;
                    for ii in inner_in1..=in2 {
                        let i = icn[idx(ii)];
                        if cv[idx(i)] == jord {
                            continue;
                        }
                        let j1 = j;
                        j = iperm[idx(i)];
                        cv[idx(i)] = jord;
                        pr[idx(j)] = j1;
                        out[idx(j1)] = in2 - ii - 1;
                        extended = true;
                        break;
                    }
                }
                if extended {
                    continue 'k_loop;
                }
                j = pr[idx(j)];
                if j == -1 {
                    continue 'jord_loop;
                }
            }
        }
        // Label 240: record new assignment along augmenting chain.
        iperm[idx(assigned_i)] = j;
        arp[idx(j)] = assigned_in2 - assigned_ii - 1;
        *numnz += 1;
        for _k in 1..=jord {
            j = pr[idx(j)];
            if j == -1 {
                continue 'jord_loop;
            }
            let ii = ip[idx(j)] + lenr[idx(j)] - out[idx(j)] - 2;
            let i = icn[idx(ii)];
            iperm[idx(i)] = j;
        }
    }

    if *numnz == n {
        return;
    }
    for i in 1..=n {
        arp[idx(i)] = 0;
    }
    let mut k = 0_i32;
    for i in 1..=n {
        if iperm[idx(i)] != 0 {
            let j = iperm[idx(i)];
            arp[idx(j)] = i;
        } else {
            k += 1;
            out[idx(k)] = i;
        }
    }
    k = 0;
    for i in 1..=n {
        if arp[idx(i)] != 0 {
            continue;
        }
        k += 1;
        let ioutk = out[idx(k)];
        iperm[idx(ioutk)] = i;
    }
}

/// `F01BRX(N, ICN, LICN, IP, LENR, IPERM, NUMNZ, IW)`
/// (`stella/strad/f01brxt.f:1-21`).
///
/// Convenience wrapper over [`f01brw`]; `iw` holds Fortran `IW(N, 5)`
/// column-major. Note that upstream aliases `CV(N+1)` with `OUT(1)` during
/// the initial bucket sort (`f01brwt.f:44,63`); here a length-`N+1` `cv`
/// slice isolates that temporary slot and copies `cv[..n]` back to
/// `iw[3*n..4*n]`.
///
/// # Panics
///
/// Panics if `iw` has length less than `5 * n` or a 1-based index is invalid.
#[allow(clippy::too_many_arguments)]
pub fn f01brx(
    n: i32,
    icn: &[i32],
    licn: i32,
    ip: &[i32],
    lenr: &[i32],
    iperm: &mut [i32],
    numnz: &mut i32,
    iw: &mut [i32],
) {
    let n_us = usize::try_from(n.max(0)).expect("non-negative n");
    let (pr, rest) = iw.split_at_mut(n_us);
    let (preord, rest) = rest.split_at_mut(n_us);
    let (arp, rest) = rest.split_at_mut(n_us);
    let (cv_col, out) = rest.split_at_mut(n_us);
    let mut cv = vec![0_i32; n_us + 1];
    f01brw(
        n,
        icn,
        licn,
        ip,
        lenr,
        iperm,
        numnz,
        pr,
        preord,
        arp,
        &mut cv,
        out,
        n + 1,
    );
    cv_col.copy_from_slice(&cv[..n_us]);
}

/// `F01BRY(N, ICN, A, LICN, LENR, IDISP, IP, IQ, LENOFF, IW, IW1, ABORT, IFAIL)`
/// (`stella/strad/f01bryt.f:1-241`).
///
/// Permutes rows and columns of a sparse matrix to block lower triangular
/// form, moving diagonal blocks to the end of `a`/`icn` and recording block
/// bounds in `idisp[0..10]` (`idisp(1), idisp(2), idisp(8..10)`).
///
/// `iw` holds Fortran `IW(N, 5)` and `iw1` holds `IW1(N, 2)` column-major.
///
/// # Panics
///
/// Panics if workspace slices are shorter than required or a 1-based index is
/// invalid.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn f01bry(
    state: &mut NagState,
    n: i32,
    icn: &mut [i32],
    a: &mut [f64],
    licn: i32,
    lenr: &mut [i32],
    idisp: &mut [i32],
    ip: &mut [i32],
    iq: &mut [i32],
    lenoff: &mut [i32],
    iw: &mut [i32],
    iw1: &mut [i32],
    abort: bool,
    ifail: &mut i32,
) {
    let n_us = usize::try_from(n.max(0)).expect("non-negative n");
    let isave = *ifail;
    *ifail = 0;

    iw1[0] = 1;
    lenoff[0] = lenr[0];
    let mut num = 0_i32;
    let mut large = 0_i32;
    if n != 1 {
        for i in 2..=n {
            lenoff[idx(i)] = lenr[idx(i)];
            iw1[idx(i)] = iw1[idx(i - 1)] + lenr[idx(i - 1)];
        }
    }
    idisp[0] = iw1[idx(n)] + lenr[idx(n)];

    let mut numnz = 0_i32;
    f01brx(n, icn, licn, &iw1[..n_us], lenr, ip, &mut numnz, iw);

    let mut err = 0_i32;
    if numnz != n && abort {
        err = 1;
    } else {
        for ii in 1..=n {
            let i = ip[idx(ii)];
            iw1[n_us + idx(ii)] = iw1[idx(i)];
            lenr[idx(ii)] = lenoff[idx(i)];
        }
        let (iw_first3, iw_rest) = iw.split_at_mut(3 * n_us);
        let ib_slice = &mut iw_rest[..n_us];
        f01brv(
            n,
            icn,
            licn,
            &iw1[n_us..2 * n_us],
            lenr,
            iq,
            ib_slice,
            &mut num,
            iw_first3,
        );

        if num == 1 {
            for i in 1..=n {
                lenr[idx(i)] = lenoff[idx(i)];
                ip[idx(i)] = i;
                iq[idx(i)] = i;
            }
            lenoff[0] = -1;
            let nz = idisp[0] - 1;
            idisp[0] = 1;
            idisp[1] = licn - nz + 1;
            large = n;
            if nz != licn {
                for k in 1..=nz {
                    let j = nz - k + 1;
                    let jj = licn - k + 1;
                    a[idx(jj)] = a[idx(j)];
                    icn[idx(jj)] = icn[idx(j)];
                }
            }
        } else {
            for ii in 1..=n {
                let i = iq[idx(ii)];
                iw[idx(ii)] = ip[idx(i)];
            }
            for i in 1..=n {
                ip[idx(i)] = iw[idx(i)];
            }

            let mut ibeg = licn + 1;
            let mut iend = licn + 1;
            large = 0;

            'block_loop: for k in 1..=num {
                let iblock = num - k + 1;
                let i1 = iw[3 * n_us + idx(iblock)];
                let i2 = if k == 1 {
                    n
                } else {
                    iw[3 * n_us + idx(iblock + 1)] - 1
                };
                large = large.max(i2 - i1 + 1);
                for ii in i1..=i2 {
                    let inew = i2 - ii + i1;
                    let iold = ip[idx(inew)];
                    if iend - idisp[0] < lenoff[idx(iold)] {
                        let mut jnpos = ibeg;
                        let ilend = idisp[0] - 1;
                        if ilend < ibeg {
                            err = 7;
                            break 'block_loop;
                        }
                        for j in ibeg..=ilend {
                            if icn[idx(j)] == 0 {
                                continue;
                            }
                            icn[idx(jnpos)] = icn[idx(j)];
                            a[idx(jnpos)] = a[idx(j)];
                            jnpos += 1;
                        }
                        idisp[0] = jnpos;
                        if iend - jnpos < lenoff[idx(iold)] {
                            err = 7;
                            break 'block_loop;
                        }
                        ibeg = licn + 1;
                        for i in 2..=n {
                            iw1[idx(i)] = iw1[idx(i - 1)] + lenoff[idx(i - 1)];
                        }
                    }

                    let irowb = iw1[idx(iold)];
                    let mut leni = 0_i32;
                    let irowe = irowb + lenoff[idx(iold)] - 1;
                    if irowe >= irowb {
                        for jj in irowb..=irowe {
                            let j = irowe - jj + irowb;
                            let jold = icn[idx(j)];
                            let jnew = iw[n_us + idx(jold)];
                            if jnew < i1 {
                                continue;
                            }
                            iend -= 1;
                            a[idx(iend)] = a[idx(j)];
                            icn[idx(iend)] = jnew;
                            ibeg = ibeg.min(j);
                            icn[idx(j)] = 0;
                            leni += 1;
                        }
                        lenoff[idx(iold)] -= leni;
                    }
                    lenr[idx(inew)] = leni;
                }
                ip[idx(i2)] = -ip[idx(i2)];
            }

            if err == 0 {
                ip[idx(n)] = -ip[idx(n)];
                idisp[1] = iend;
                if ibeg <= licn {
                    let mut jnpos = ibeg;
                    let ilend = idisp[0] - 1;
                    for j in ibeg..=ilend {
                        if icn[idx(j)] == 0 {
                            continue;
                        }
                        icn[idx(jnpos)] = icn[idx(j)];
                        a[idx(jnpos)] = a[idx(j)];
                        jnpos += 1;
                    }
                    idisp[0] = jnpos;
                }
            }
        }
    }

    if err != 0 {
        *ifail = err;
        if (isave / 10) % 10 != 0 {
            let mut nerr = 0_i32;
            x04aaf(state, 0, &mut nerr);
            let _ = x04baf(nerr, "");
            if err == 1 {
                let _ = x04baf(
                    nerr,
                    " MATRIX IS STRUCTURALLY SINGULAR - DECOMPOSITION ABORTED",
                );
                let _ = x04baf(nerr, &format!("  RANK = {numnz:6}"));
            } else if err == 7 {
                let _ = x04baf(
                    nerr,
                    &format!(
                        " LICN NOT BIG ENOUGH FOR PERMUTATION - INCREASE BY{n:6}"
                    ),
                );
            }
        }
    }

    idisp[7] = numnz;
    idisp[8] = num;
    idisp[9] = large;
}

/// `F01BRZ(NC, MAXA, A, INUM, JPTR, JNUM)` (`stella/strad/f01brzt.f:1-79`).
///
/// Sorts sparse entries `(a, inum, jnum)` in place into order of `jnum`,
/// setting `jptr[..nc]` to the 1-based start offset of each bucket.
///
/// # Panics
///
/// Panics if `jptr` has length less than `nc` or a 1-based index is invalid.
pub fn f01brz(
    nc: i32,
    maxa: i32,
    a: &mut [f64],
    inum: &mut [i32],
    jptr: &mut [i32],
    jnum: &mut [i32],
) {
    let nc_us = usize::try_from(nc.max(0)).expect("non-negative nc");
    for slot in &mut jptr[..nc_us] {
        *slot = 0;
    }
    for k in 1..=maxa {
        let j = jnum[idx(k)];
        jptr[idx(j)] += 1;
    }
    let mut k = 1_i32;
    for j in 1..=nc {
        let kr = k + jptr[idx(j)];
        jptr[idx(j)] = k;
        k = kr;
    }
    for i in 1..=maxa {
        let mut jce = jnum[idx(i)];
        if jce == 0 {
            continue;
        }
        let mut ace = a[idx(i)];
        let mut ice = inum[idx(i)];
        jnum[idx(i)] = 0;
        for _j in 1..=maxa {
            let loc = jptr[idx(jce)];
            jptr[idx(jce)] += 1;
            let acep = a[idx(loc)];
            let icep = inum[idx(loc)];
            let jcep = jnum[idx(loc)];
            a[idx(loc)] = ace;
            inum[idx(loc)] = ice;
            jnum[idx(loc)] = 0;
            if jcep == 0 {
                break;
            }
            ace = acep;
            ice = icep;
            jce = jcep;
        }
    }
    let mut ja = 1_i32;
    for j in 1..=nc {
        let jb = jptr[idx(j)];
        jptr[idx(j)] = ja;
        ja = jb;
    }
}
