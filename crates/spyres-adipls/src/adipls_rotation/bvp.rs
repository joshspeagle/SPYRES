// SPDX-License-Identifier: GPL-3.0-or-later
//! Second-order rotational splitting BVP routines `uhx` and `sph`.

use spyres_math::{f_sqrt_mesa, libm_pow};

use crate::error::AdiplsError;
use crate::gensr::derive;
use crate::gensr_nrk::{nrk, NrkDims};

use super::{oms2_single, pi_atan};

/// Right-hand side of the `uhx` boundary-value problem (`rhskdbh`,
/// `adipls/adipack.c/adipls/uhx.d.f:86-130`). `aq` has leading dimension 10
/// and starts at the second mesh point of the caller.
pub fn rhskdbh(
    cs: &[f64; 50],
    x: f64,
    y: &[f64],
    aq: &[f64],
    f: &mut [f64],
    fd: &mut [f64],
    ifd: usize,
    n: usize,
) {
    let oms2 = f64::from(oms2_single(cs));
    let pi = pi_atan();
    let a = |i: usize| aq[(n - 1) * 10 + i - 1];
    let q = a(1);
    let rho = a(2);
    let dom = a(3);
    let d2om = a(4);
    let omgrtp = a(5);
    let b1 = 8.0_f64 * pi * libm_pow(x, 6.0_f64) * rho * omgrtp * dom
        / (3.0_f64 * libm_pow(q, 2.0_f64));
    let b2 = libm_pow(x, 3.0_f64)
        * (4.0_f64 * omgrtp * dom
            + 2.0_f64 * x * (dom * dom + omgrtp * d2om) / 3.0_f64)
        / q;
    let b = -(b1 + b2) / oms2;
    fd[0] = 0.0;
    fd[ifd] = 1.0;
    f[0] = fd[0] * y[0] + fd[ifd] * y[1];
    fd[1] = 4.0_f64 / (x * x);
    fd[ifd + 1] = (2.0_f64 / x) - 8.0_f64 * pi * x * x * rho / q;
    f[1] = fd[1] * y[0] + fd[ifd + 1] * y[1] + b;
}

/// Boundary conditions of the `uhx` problem (`bckdbh`,
/// `adipls/adipack.c/adipls/uhx.d.f:139-181`). `nn` is `common/nnpts/`.
pub fn bckdbh(
    cs: &[f64; 50],
    x1: f64,
    x2: f64,
    y1: &[f64],
    y2: &[f64],
    aq: &[f64],
    g: &mut [f64],
    gd: &mut [f64],
    ig: usize,
    nn: usize,
) {
    let oms2 = f64::from(oms2_single(cs));
    let a = |i: usize| aq[(nn - 1) * 10 + i - 1];
    let q = a(1);
    let dom = a(3);
    let omgrtp = a(5);
    let s = libm_pow(x2, 4.0_f64)
        * omgrtp
        * (5.0_f64 * omgrtp + 2.0_f64 * x2 * dom)
        / (3.0_f64 * q)
        / oms2;
    gd[0] = -1.0;
    gd[ig] = x1;
    g[0] = gd[0] * y1[0] + gd[ig] * y1[1];
    gd[1] = 1.0;
    gd[ig + 1] = x2;
    g[1] = gd[1] * y2[0] + gd[ig + 1] * y2[1] - s;
}

/// Solution `u(2, nn)` of the second-order distortion problem (`uhx`,
/// `adipls/adipack.c/adipls/uhx.d.f:1-78`). `u` has leading dimension 2 and
/// the routine runs `nrk` three times.
///
/// # Errors
///
/// Propagates [`nrk`] errors.
pub fn uhx(
    cs: &[f64; 50],
    x: &[f64],
    u: &mut [f64],
    aa: &[f64],
    omgrtp: &[f64],
    ia: usize,
    nn: usize,
) -> Result<(), AdiplsError> {
    let nn1 = nn - 1;
    let mut dom = vec![0.0_f64; nn];
    let mut d2om = vec![0.0_f64; nn];
    derive(x, omgrtp, &mut dom, nn, 1, 1, 1, 1);
    derive(x, &dom, &mut d2om, nn, 1, 1, 1, 1);
    let pi = pi_atan();
    let mut aq = vec![0.0_f64; 10 * nn];
    for n in 1..=nn {
        let q = aa[(n - 1) * ia] * libm_pow(x[n - 1], 3.0_f64);
        let rho = aa[(n - 1) * ia] * aa[(n - 1) * ia + 4] / (4.0_f64 * pi);
        let c = (n - 1) * 10;
        aq[c] = q;
        aq[c + 1] = rho;
        aq[c + 2] = dom[n - 1];
        aq[c + 3] = d2om[n - 1];
        aq[c + 4] = omgrtp[n - 1];
    }
    let mut v = vec![1_usize, 2];
    let mut ea = vec![0.0_f64; 6];
    let mut det = 0.0_f64;
    let mut zk: Vec<f64> = Vec::new();
    let mut iter = 0;
    loop {
        let mut rhs = |xv: f64,
                       y: &[f64],
                       _zk: &[f64],
                       _ap: &[f64],
                       aqs: &[f64],
                       f: &mut [f64],
                       fd: &mut [f64],
                       _h: &mut [f64],
                       _hd: &mut [f64],
                       ifd: usize,
                       n: usize| {
            rhskdbh(cs, xv, y, aqs, f, fd, ifd, n);
        };
        let mut bc = |x1: f64,
                      x2: f64,
                      y1: &[f64],
                      y2: &[f64],
                      _zk: &[f64],
                      _ap: &[f64],
                      aqs: &[f64],
                      g: &mut [f64],
                      gd: &mut [f64],
                      ig: usize,
                      _id: usize,
                      _n: usize| {
            bckdbh(cs, x1, x2, y1, y2, aqs, g, gd, ig, nn1);
        };
        nrk(
            &x[1..],
            &mut u[2..],
            &mut zk,
            &[],
            &aq[10..],
            &mut rhs,
            &mut bc,
            NrkDims {
                ii: 2,
                kk: 0,
                ka: 1,
                kb: 1,
                ki: 0,
                nn: nn - 1,
                id: 2,
            },
            1.0,
            &mut ea,
            &mut det,
            &mut v,
            0,
        )?;
        // uhx.d.f:67-68
        u[0] = 0.0;
        u[1] = u[3];
        iter += 1;
        if iter >= 3 {
            break;
        }
    }
    Ok(())
}

/// Right-hand side of the `sph` problem (`rhskdbsph`,
/// `adipls/adipack.c/adipls/sph.d.f:141-214`). `aq` has leading dimension 20
/// and starts at the second mesh point of the caller.
pub fn rhskdbsph(
    x: f64,
    y: &[f64],
    zk: &[f64],
    aq: &[f64],
    f: &mut [f64],
    fd: &mut [f64],
    ifd: usize,
    n: usize,
) {
    let a = |i: usize| aq[(n - 1) * 20 + i - 1];
    let omgrtp = 1.0_f64;
    let dom = a(3);
    let xi = a(6);
    let eta = a(7);
    let dpr = a(8);
    let drho = a(9);
    let rho = a(2);
    let sl = a(10);
    let uu = a(12);
    let freq = a(13);
    let el = a(14);
    let deta = a(17);
    let dxi = a(18);
    let ell = el * (el + 1.0_f64);
    let p1 = 2.0_f64 * omgrtp * x * freq / sl * (xi + eta) / ell;
    let p2 = 2.0_f64 * x * freq / sl * omgrtp * eta;
    let p = -p1 + p2;
    let s1 =
        -(2.0_f64 * omgrtp / freq * (xi / x + (uu - 1.0_f64 / x) * eta - deta));
    let s2 = 2.0_f64 * omgrtp / (freq * ell)
        * (ell * eta / x + (uu - 1.0_f64 / x) * (eta + xi) - deta - dxi);
    let s3 = 2.0_f64 * dom / freq * (eta - (eta + xi) / ell);
    let s = s1 + s2 + s3;
    fd[0] = -(2.0_f64 / x + drho / rho + uu);
    fd[ifd] = ell / x - freq * freq * x / sl;
    fd[2 * ifd] = -(2.0_f64 * x * freq * freq / sl * eta);
    f[0] = fd[0] * y[0] + fd[ifd] * y[1] + fd[2 * ifd] * zk[0] + p;
    fd[1] = 1.0_f64 / x + dpr * uu / (rho * libm_pow(freq, 2.0_f64) * x);
    fd[ifd + 1] = -(1.0_f64 / x - uu);
    fd[2 * ifd + 1] = -(2.0_f64 * uu * dpr / rho / freq / freq / x * xi);
    f[1] = fd[1] * y[0] + fd[ifd + 1] * y[1] + fd[2 * ifd + 1] * zk[0] + s;
}

/// Boundary conditions of the `sph` problem (`bckdbsph`,
/// `adipls/adipack.c/adipls/sph.d.f:222-294`). `nn` is `common/nnpts/` and
/// `l = 2` is the upstream local second point.
pub fn bckdbsph(
    x1: f64,
    x2: f64,
    y1: &[f64],
    y2: &[f64],
    zk: &[f64],
    aq: &[f64],
    g: &mut [f64],
    gd: &mut [f64],
    ig: usize,
    nn: usize,
) {
    let l = 2_usize;
    let a = |i: usize, n: usize| aq[(n - 1) * 20 + i - 1];
    let rho1 = a(2, l);
    let rho2 = a(2, nn);
    let drho1 = a(9, l);
    let drho2 = a(9, nn);
    let xi1 = a(6, l);
    let xi2 = a(6, nn);
    let eta1 = a(7, l);
    let eta2 = a(7, nn);
    let sl1 = a(10, l);
    let sl2 = a(10, nn);
    let uu1 = a(12, l);
    let uu2 = a(12, nn);
    let omgrtp1 = 1.0_f64;
    let omgrtp2 = 1.0_f64;
    let freq = a(13, 1);
    let el = a(14, 1);
    let ell = el * (el + 1.0_f64);
    let t =
        2.0_f64 * omgrtp1 * freq * x1 / ell / sl1 * (ell * eta1 - xi1 - eta1);
    let p = -(2.0_f64 * omgrtp2 * x2 * freq / sl2 / ell
        * (xi2 + eta2 - ell * eta2));
    gd[0] = -(uu1 + 2.0_f64 / x1 + drho1 / rho1) - (el - 1.0_f64) / x1;
    gd[ig] = -(x1 * freq * freq / sl1) + ell / x1;
    gd[2 * ig] = -(2.0_f64 * x1 * freq * freq * eta1 / sl1);
    g[0] = gd[0] * y1[0] + gd[ig] * y1[1] + gd[2 * ig] * zk[0] + t;
    gd[1] = 1.0;
    gd[ig + 1] = 0.0;
    gd[2 * ig + 1] = 0.0;
    g[1] = gd[1] * y2[0] + gd[ig + 1] * y2[1] + gd[2 * ig + 1] * zk[0];
    gd[2] = -uu2 - drho2 / rho2;
    gd[ig + 2] = -(x2 * freq * freq / sl2);
    gd[2 * ig + 2] = -(2.0_f64 * x2 * freq * freq / sl2 * eta2);
    g[2] = gd[2] * y2[0] + gd[ig + 2] * y2[1] + gd[2 * ig + 2] * zk[0] + p;
}

/// Displacement `xis(2, nn)` for the rotational perturbation (`sph`,
/// `adipls/adipack.c/adipls/sph.d.f:1-131`). `xis` has leading dimension 2;
/// `sig` is the squared frequency.
///
/// # Errors
///
/// Propagates [`nrk`] errors.
pub fn sph(
    x: &[f64],
    y: &[f64],
    xis: &mut [f64],
    aa: &[f64],
    omgrtp: &[f64],
    el: f64,
    sig: f64,
    iy: usize,
    ia: usize,
    nn: usize,
) -> Result<(), AdiplsError> {
    let nn1 = nn - 1;
    let mut dom = vec![0.0_f64; nn];
    let mut d2om = vec![0.0_f64; nn];
    derive(x, omgrtp, &mut dom, nn, 1, 1, 1, 1);
    derive(x, &dom, &mut d2om, nn, 1, 1, 1, 1);
    let pi = pi_atan();
    let ell = el * (el + 1.0_f64);
    let freq = f_sqrt_mesa(sig);
    let av = |i: usize, n: usize| aa[(n - 1) * ia + i - 1];
    let mut aq = vec![0.0_f64; 20 * nn];
    let mut eta = vec![0.0_f64; nn];
    let mut xi = vec![0.0_f64; nn];
    let mut etaxi = vec![0.0_f64; nn];
    for n in 1..=nn {
        let xn = x[n - 1];
        let q = av(1, n) * libm_pow(xn, 3.0_f64);
        let rho = av(1, n) * av(5, n) / (4.0_f64 * pi);
        xi[n - 1] = y[(n - 1) * iy];
        eta[n - 1] = y[(n - 1) * iy + 1] / ell;
        let dpr = -(av(1, n) * av(1, n) * av(5, n) * xn / (4.0_f64 * pi));
        let drho = -(av(1, n) * av(5, n) * (av(2, n) + av(4, n))
            / (4.0_f64 * pi * xn));
        let sl = av(1, n) * libm_pow(xn, 2.0_f64) / av(2, n);
        let dlnpr = -(av(2, n) / xn);
        let uu = av(4, n) / xn;
        let c = (n - 1) * 20;
        aq[c] = q;
        aq[c + 1] = rho;
        aq[c + 2] = dom[n - 1];
        aq[c + 3] = d2om[n - 1];
        aq[c + 4] = omgrtp[n - 1];
        aq[c + 5] = xi[n - 1];
        aq[c + 6] = eta[n - 1];
        aq[c + 7] = dpr;
        aq[c + 8] = drho;
        aq[c + 9] = sl;
        aq[c + 10] = dlnpr;
        aq[c + 11] = uu;
        aq[c + 12] = freq;
        aq[c + 13] = el;
        etaxi[n - 1] = eta[n - 1] + xi[n - 1];
    }
    let mut detaxi = vec![0.0_f64; nn];
    let mut deta = vec![0.0_f64; nn];
    let mut dxi = vec![0.0_f64; nn];
    derive(x, &etaxi, &mut detaxi, nn, 1, 1, 1, 1);
    derive(x, &eta, &mut deta, nn, 1, 1, 1, 1);
    derive(x, &xi, &mut dxi, nn, 1, 1, 1, 1);
    for n in 1..=nn {
        let c = (n - 1) * 20;
        aq[c + 14] = detaxi[n - 1];
        aq[c + 16] = deta[n - 1];
        aq[c + 17] = dxi[n - 1];
    }
    let mut v = vec![1_usize, 2];
    let mut ea = vec![0.0_f64; 6];
    let mut det = 0.0_f64;
    let mut zk = vec![1.0_f64];
    for e in &mut xis[..2 * nn] {
        *e = 0.0;
    }
    let mut iter = 0;
    loop {
        let mut rhs = |xv: f64,
                       yy: &[f64],
                       zkv: &[f64],
                       _ap: &[f64],
                       aqs: &[f64],
                       f: &mut [f64],
                       fd: &mut [f64],
                       _h: &mut [f64],
                       _hd: &mut [f64],
                       ifd: usize,
                       n: usize| {
            rhskdbsph(xv, yy, zkv, aqs, f, fd, ifd, n);
        };
        let mut bc = |x1: f64,
                      x2: f64,
                      y1: &[f64],
                      y2: &[f64],
                      zkv: &[f64],
                      _ap: &[f64],
                      aqs: &[f64],
                      g: &mut [f64],
                      gd: &mut [f64],
                      ig: usize,
                      _id: usize,
                      _n: usize| {
            bckdbsph(x1, x2, y1, y2, zkv, aqs, g, gd, ig, nn1);
        };
        nrk(
            &x[1..],
            &mut xis[2..],
            &mut zk,
            &[],
            &aq[20..],
            &mut rhs,
            &mut bc,
            NrkDims {
                ii: 2,
                kk: 1,
                ka: 1,
                kb: 2,
                ki: 0,
                nn: nn - 1,
                id: 2,
            },
            1.0,
            &mut ea,
            &mut det,
            &mut v,
            0,
        )?;
        iter += 1;
        if iter >= 3 {
            break;
        }
    }
    xis[0] = xis[2];
    xis[1] = xis[3];
    Ok(())
}
