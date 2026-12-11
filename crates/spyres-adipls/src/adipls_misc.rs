// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust ports of small MESA 26.4.1 `adipls/adipack.c/adipls/` routines
//! that the `mdintg = 5` path does not call (`#171`, `#1301`):
//! [`anldet`] (`anldet.d.f`), [`trnmod`] (`trnmod.n.d.f`), [`set_rotation`]
//! (`set_rotation.c.d.f`) and [`nrtssl`] (`nrtssl.d.f`).
//!
//! `common` blocks become arguments or return values, file and terminal I/O
//! is not reproduced (the caller supplies data that upstream reads from
//! units), and `write(istdpr, ...)` diagnostics are omitted.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::manual_midpoint,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use crate::gensr::{lir, vinta, LirState};
use spyres_math::{f_add_mesa, f_div_mesa, f_sqrt_mesa, f_sub_mesa};

/// Single-precision `1.e-10` promoted to double (`nrtssl.d.f:88`).
const SP_1E_10: f64 = 1.0e-10_f32 as f64;
/// Single-precision `1.e-9` promoted to double (`trnmod.n.d.f:71`).
const SP_1E_9: f64 = 1.0e-9_f32 as f64;

/// Modify the 4x4 determinant of the Richardson-free matching system for
/// the evanescent-core transformation (`anldet`,
/// `adipls/adipack.c/adipls/anldet.d.f:1-68`).
///
/// `ds1` is column-major `(4, 4)`, `c` has 4 entries, `y` is column-major
/// `(iy, nn + 1)` and `aa` column-major `(ia, nn)`. `alb` and `els` come from
/// `common/rhsdat/`. `nfit` is the 1-based fitting point.
pub fn anldet(
    ds1: &mut [f64; 16],
    c: &mut [f64; 4],
    y: &mut [f64],
    iy: usize,
    aa: &[f64],
    ia: usize,
    nn: usize,
    nfit: usize,
    alb: f64,
    els: f64,
) {
    let d = |i: usize, j: usize| (j - 1) * 4 + i - 1;
    // anldet.d.f:31-33
    let fct = alb * aa[(nfit - 1) * ia + 4] / (els * aa[(nfit - 1) * ia]);
    let cc = (ds1[d(3, 1)] - fct * ds1[d(1, 1)])
        / (fct * ds1[d(1, 2)] - ds1[d(3, 2)]);
    let cs = (ds1[d(3, 3)] - fct * ds1[d(1, 3)])
        / (fct * ds1[d(1, 4)] - ds1[d(3, 4)]);
    // anldet.d.f:34-39
    for i in 1..=4 {
        ds1[d(i, 1)] += cc * ds1[d(i, 2)];
        ds1[d(i, 3)] += cs * ds1[d(i, 4)];
        let dd = ds1[d(i, 2)];
        ds1[d(i, 2)] = -ds1[d(i, 3)];
        ds1[d(i, 3)] = dd;
    }
    // anldet.d.f:41-43
    for j in 1..=4 {
        for k in 3..=4 {
            ds1[d(k, j)] -= fct * ds1[d(k - 2, j)];
        }
    }
    // anldet.d.f:45-46 compute detr and dets, used only in the diagnostics.
    // anldet.d.f:53-54
    c[1] -= cc * c[0];
    c[3] -= cs * c[2];
    // anldet.d.f:58-60
    for n in 1..=nfit {
        for i in 1..=4 {
            y[(n - 1) * iy + i - 1] += cc * y[(n - 1) * iy + i + 3];
        }
    }
    // anldet.d.f:62-66
    for n in (nfit + 1)..=(nn + 1) {
        for i in 1..=4 {
            y[(n - 1) * iy + i - 1] += cs * y[(n - 1) * iy + i + 3];
        }
    }
}

/// Outputs of [`trnmod`] (the `ntrnct`, `xtrnc1`, `ntrns1`, `nw1`, `nibc`,
/// `nn` and `fulmod` arguments of upstream).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrnmodOutput {
    /// Index of the first retained mesh point.
    pub ntrnct: i32,
    /// Radius at the truncation point (0 for the full model).
    pub xtrnc1: f64,
    /// Number of surface points dropped.
    pub ntrns1: i32,
    /// First mesh point of the integration.
    pub nw1: i32,
    /// Index of the innermost boundary-condition point.
    pub nibc: i32,
    /// Number of mesh points after truncation.
    pub nn: i32,
    /// Whether the full model is used.
    pub fulmod: bool,
}

/// Mesh truncation at the centre and surface (`trnmod`,
/// `adipls/adipack.c/adipls/trnmod.n.d.f:1-93`).
///
/// `x` is the mesh (`nn` points), `data7` is `data(7)` of `common/rhsdat/`
/// and `iriche` is from `common/cincnt/`. `nn0` is unused upstream.
#[must_use]
pub fn trnmod(
    x: &[f64],
    _nn0: i32,
    xtrnct: f64,
    ntrnsf: i32,
    data7: f64,
    iriche: i32,
    nn: i32,
) -> TrnmodOutput {
    let mut ntrnct: i32 = 1;
    let mut xtrnc1 = 0.0_f64;
    let mut ntrns1: i32;
    let singsf = data7 >= 0.0;
    // trnmod.n.d.f:27-36
    let mut nns = if singsf { nn - 1 } else { nn };
    // trnmod.n.d.f:38-43
    if ntrnsf >= 1 {
        nns -= ntrnsf;
        ntrns1 = ntrnsf;
    } else {
        ntrns1 = 0;
    }
    // trnmod.n.d.f:47-53
    if xtrnct > 0.0 {
        for n in 1..=nn {
            ntrnct = n;
            if x[(n - 1) as usize] >= xtrnct {
                break;
            }
        }
    }
    // trnmod.n.d.f:57-69
    if iriche == 1 && (nns - ntrnct) % 2 == 1 {
        if ntrnsf >= 1 {
            ntrns1 += 1;
        } else {
            ntrnct += 1;
        }
    }
    let (nw1, nibc, fulmod);
    if ntrnct <= 1 && x[0] <= SP_1E_9 {
        nw1 = 1;
        nibc = 2;
        fulmod = true;
    } else {
        fulmod = false;
        xtrnc1 = x[(ntrnct - 1) as usize];
        nw1 = ntrnct;
        nibc = ntrnct;
    }
    let nn = if ntrns1 > 0 { nn - ntrns1 } else { nn };
    TrnmodOutput {
        ntrnct,
        xtrnc1,
        ntrns1,
        nw1,
        nibc,
        nn,
        fulmod,
    }
}

/// Interpolate a tabulated rotation profile onto the mesh (`set_rotation`,
/// `adipls/adipack.c/adipls/set_rotation.c.d.f:1-72`).
///
/// Upstream reads the file name from standard input and the table `(xr,
/// omegar)` from that file on first use; here the caller supplies the `nnr`
/// table points. `omgrtp` receives the rate at each of the `nn` mesh points
/// of `x` (`common/comgrp/`).
pub fn set_rotation(
    x: &[f64],
    nn: usize,
    xr: &[f64],
    omegar: &[f64],
    nnr: usize,
    omgrtp: &mut [f64],
) {
    let mut state = LirState::default();
    // set_rotation.c.d.f:65-67
    for n in 1..=nn {
        let _inter = lir(
            x[n - 1],
            xr,
            &mut omgrtp[n - 1..],
            omegar,
            1,
            1,
            nnr,
            i32::try_from(n).unwrap_or(i32::MAX),
            &mut state,
        );
    }
}

/// Workspace returned by [`nrtssl`]: for each mesh point, the four blocks of
/// `ii` values `f`, `dy/dx`, mean `f`, and relative difference (the
/// `w(ierr...)` area printed by `printw`).
#[derive(Debug, Clone, PartialEq)]
pub struct NrtsslOutput {
    /// Block size `ii`.
    pub ii: usize,
    /// `4 * ii` values per mesh point, in mesh order.
    pub err: Vec<f64>,
}

/// Test a solution from `nrk` by comparing `dy/dx` with the right-hand side
/// (`nrtssl`, `adipls/adipack.c/adipls/nrtssl.d.f:1-119`).
///
/// `rhs(x, y, zk, ap, aq, f, fd, h, hd, ii, n, 1)` is the `nrk` right-hand
/// side callback with `f` of length `ii` and `fd` of length `ii * ik`. The
/// printed tables (`ndpr`, `idiag`) are not reproduced; the workspace they
/// print is returned.
pub fn nrtssl<F>(
    x: &[f64],
    y: &[f64],
    zk: &[f64],
    ap: &[f64],
    aq: &[f64],
    mut rhs: F,
    ii: usize,
    kk: usize,
    nn: usize,
    id: usize,
) -> NrtsslOutput
where
    F: FnMut(
        f64,
        &[f64],
        &[f64],
        &[f64],
        &[f64],
        &mut [f64],
        &mut [f64],
        &mut [f64],
        &mut [f64],
        usize,
        usize,
        usize,
    ),
{
    let ik = ii + kk;
    let nfd = ik * ii;
    let nerr = 4 * ii;
    let mut f_buf = [vec![0.0_f64; ii], vec![0.0_f64; ii]];
    let mut fd_buf = [vec![0.0_f64; nfd], vec![0.0_f64; nfd]];
    let mut h = [0.0_f64; 1];
    let mut hd = [0.0_f64; 2];
    let mut err = vec![0.0_f64; nerr * nn];
    let (mut in0, mut in1) = (0_usize, 1_usize);
    for n in 1..=nn {
        // nrtssl.d.f:54-72
        fd_buf[in1].fill(0.0);
        let (f_cur, fd_cur) = (&mut f_buf[in1], &mut fd_buf[in1]);
        rhs(
            x[n - 1],
            &y[(n - 1) * id..],
            zk,
            ap,
            aq,
            f_cur,
            fd_cur,
            &mut h,
            &mut hd,
            ii,
            n,
            1,
        );
        let base = (n - 1) * nerr;
        for i in 1..=ii {
            err[base + i - 1] = f_buf[in1][i - 1];
        }
        if n != 1 {
            let np = n - 1;
            let dx = x[n - 1] - x[np - 1];
            for i in 1..=ii {
                let dydx = f_div_mesa(
                    f_sub_mesa(
                        y[(n - 1) * id + i - 1],
                        y[(np - 1) * id + i - 1],
                    ),
                    dx,
                );
                let fmean = 0.5_f64 * (f_buf[in1][i - 1] + f_buf[in0][i - 1]);
                err[base + ii + i - 1] = dydx;
                err[base + 2 * ii + i - 1] = fmean;
                err[base + 3 * ii + i - 1] = f_div_mesa(
                    f_sub_mesa(dydx, fmean),
                    f_add_mesa(fmean.abs(), SP_1E_10),
                );
            }
        }
        std::mem::swap(&mut in0, &mut in1);
    }
    NrtsslOutput { ii, err }
}

/// Outputs of [`testri`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TestriOutput {
    /// Relative change in the solution between Richardson orders (`dsolrc`).
    pub dsolrc: f64,
    /// Convergence flag (`isigcv`): `1` accepted, `-2` rejected.
    pub isigcv: i32,
    /// Status (`istatus`): `5` accepted, `4` rejected.
    pub istatus: i32,
}

/// Single-precision `0.1` promoted to double (`adipls.c.d.f:2300`).
const SP_0P1: f64 = 0.1_f32 as f64;
/// Single-precision `1.e-6` promoted to double (`adipls.c.d.f:2241`).
const SP_1E_6: f64 = 1.0e-6_f32 as f64;

/// Test of Richardson extrapolation (`testri`,
/// `adipls/adipack.c/adipls/adipls.c.d.f:2206-2325`).
///
/// `y` and `yri` are the eigenfunctions from the two orders (leading
/// dimensions `iy`, `iyri`), `aa` has leading dimension `ia`. The `idgtri`
/// diagnostics and the Richardson messages are not reproduced.
#[must_use]
pub fn testri(
    x: &[f64],
    y: &[f64],
    yri: &[f64],
    iy: usize,
    iyri: usize,
    nn: usize,
    iasn: usize,
    aa: &[f64],
    ia: usize,
    el: f64,
    sigrc1: f64,
    sigrc2: f64,
    dsgrcp: f64,
) -> TestriOutput {
    let iw = 10_usize;
    let nc = if x[0] == 0.0_f64 { 2 } else { 1 };
    let mut wrk = vec![0.0_f64; iw * nn.max(1)];
    let mut x1 = vec![0.0_f64; nn.max(1)];
    let w = |i: usize, n: usize| (n - 1) * iw + i - 1;
    let mut n1 = 0_usize;
    if el > SP_1E_6 {
        let elli = 1.0_f64 / (el * (el + 1.0_f64));
        let ellis = f_sqrt_mesa(elli);
        let mut n = nc;
        while n <= nn {
            n1 += 1;
            let (y1, y2) = (y[(n - 1) * iy], y[(n - 1) * iy + 1]);
            let (r1, r2) = (yri[(n - 1) * iyri], yri[(n - 1) * iyri + 1]);
            wrk[w(3, n1)] =
                x[n - 1] * f_sqrt_mesa(aa[(n - 1) * ia] * aa[(n - 1) * ia + 4]);
            wrk[w(4, n1)] = wrk[w(3, n1)] * (y1 - r1);
            wrk[w(5, n1)] = ellis * wrk[w(3, n1)] * (y2 - r2);
            wrk[w(6, n1)] = wrk[w(3, n1)] * y1;
            wrk[w(7, n1)] = ellis * wrk[w(3, n1)] * y2;
            x1[n1 - 1] = x[n - 1];
            wrk[w(1, n1)] =
                wrk[w(6, n1)] * wrk[w(6, n1)] + wrk[w(7, n1)] * wrk[w(7, n1)];
            wrk[w(2, n1)] =
                wrk[w(4, n1)] * wrk[w(4, n1)] + wrk[w(5, n1)] * wrk[w(5, n1)];
            n += iasn;
        }
    } else {
        let mut n = nc;
        while n <= nn {
            n1 += 1;
            let y1 = y[(n - 1) * iy];
            let r1 = yri[(n - 1) * iyri];
            wrk[w(3, n1)] =
                x[n - 1] * f_sqrt_mesa(aa[(n - 1) * ia] * aa[(n - 1) * ia + 4]);
            wrk[w(4, n1)] = wrk[w(3, n1)] * (y1 - r1);
            wrk[w(6, n1)] = wrk[w(3, n1)] * y1;
            x1[n1 - 1] = x[n - 1];
            wrk[w(1, n1)] = wrk[w(6, n1)] * wrk[w(6, n1)];
            wrk[w(2, n1)] = wrk[w(4, n1)] * wrk[w(4, n1)];
            n += iasn;
        }
    }
    let nn1 = n1;
    // vinta(x1, wrk(1,1), wrk(3,1), nn1, iw, iw) and the row-2 -> row-4 call
    let a_copy = wrk.clone();
    vinta(&x1, &a_copy, &mut wrk[2..], nn1, iw, iw);
    let a_copy = wrk.clone();
    vinta(&x1, &a_copy[1..], &mut wrk[3..], nn1, iw, iw);
    let dsolrc = wrk[w(4, nn1)] / wrk[w(3, nn1)];
    let dsig = (sigrc1 - sigrc2).abs();
    let dsigr = dsig / sigrc1;
    if dsig > 10.0_f64 * dsgrcp || dsolrc > 5.0_f64 * dsigr || dsolrc > SP_0P1 {
        TestriOutput {
            dsolrc,
            isigcv: -2,
            istatus: 4,
        }
    } else {
        TestriOutput {
            dsolrc,
            isigcv: 1,
            istatus: 5,
        }
    }
}
