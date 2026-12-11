// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust ports of the MESA 26.4.1 ADIPLS rotational-splitting routines
//! `uhx`, `rhskdbh`, `bckdbh` (`adipls/adipack.c/adipls/uhx.d.f`), `sph`,
//! `rhskdbsph`, `bckdbsph` (`sph.d.f`), `delta1`, `delta2`, `delta3` and
//! `rotker` (`rotker.c.d.f`) (`#171`, `#1301`).
//!
//! Fidelity notes for the replay pass:
//!
//! - Variables upstream declares `real` (`mass`, `rad`, `gconst`, `oms2`,
//!   `oms`, `f4`, `f4int`) are rounded to `f32`, and the expression for
//!   `oms2` is evaluated in single precision (see [`oms2_single`]).
//! - A real-constant power (`x**2.`, `x**3.`, `x**4.`, `x**6.`) is a call to
//!   glibc `pow` in the reference object (the ADIPLS makefile compiles with no
//!   `-O` flag, so gfortran does not fold `pow(x, 2.)` to `x * x`; `nm -u` and
//!   `objdump -dr` of `uhx`, `sph`, `delta1`, `delta2` and `delta3` show 5, 3,
//!   9, 5 and 6 `pow` calls, one per such site). Each goes through
//!   `spyres_math::libm_pow`. Integer powers (`dom**2`) stay `dom * dom`.
//! - `4./3.` (`delta1.d.f:86`, `delta3.d.f:132`) is a constant expression of
//!   two default `real` literals, so it is folded in single precision and
//!   widened (`1.3333334`), not `4.0_f64 / 3.0_f64`.
//! - Unit I/O (`write(77)`, `write(78)`, `del3test`, `write(idsrkr)`) is not
//!   reproduced; [`rotker`] returns the kernel record instead.
//! - `write`/`print` diagnostics are omitted.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use spyres_math::{
    atan, f_add_mesa, f_div_mesa, f_mul_mesa, f_sqrt_mesa, f_sub_mesa, libm_pow,
};

use crate::error::AdiplsError;
use crate::gensr::{derive, vinta};
use crate::gensr_nrk::{nrk, NrkDims};

/// Single-precision `1.e-6` promoted to double.
const SP_1E_6: f64 = 1.0e-6_f32 as f64;
/// `real gconst = 6.67e-11` (single-precision literal).
const GCONST: f32 = 6.67e-11_f32;

/// `pi = 4.d0*atan(1.d0)`.
fn pi_atan() -> f64 {
    4.0_f64 * atan(1.0_f64)
}

/// `real oms2 = gconst * mass / (rad * rad * rad)` with `mass = cs(2)/1000`
/// and `rad = cs(3)/100` stored as default `real` and the quotient evaluated
/// in single precision (`delta1.d.f:34-39`, `rotker.c.d.f:59-65`).
#[must_use]
pub fn oms2_single(cs: &[f64; 50]) -> f32 {
    let mass = (cs[1] / 1000.0_f64) as f32;
    let rad = (cs[2] / 100.0_f64) as f32;
    // `delta3.d.o` +0x137 `divss %xmm2,%xmm1`: `gconst*mass` is the
    // destination; `cs(2) = cs(3) = 0` makes `0/0` here (#1606).
    divss_x86(GCONST * mass, rad * rad * rad)
}

/// x86 SSE default NaN for single precision (`0xFFC00000`), which
/// `cvtss2sd` widens to `0xFFF8000000000000`.
const X86_DEFAULT_NAN_F32: u32 = 0xFFC0_0000;

/// Single-precision `divss src, dst` with x86 SSE NaN rules: a NaN
/// destination wins over a NaN source (each quieted), and an invalid
/// operation gives the x86 default NaN on every host (#1606).
fn divss_x86(dst: f32, src: f32) -> f32 {
    let r = dst / src;
    if !r.is_nan() {
        r
    } else if dst.is_nan() {
        f32::from_bits(dst.to_bits() | 0x0040_0000)
    } else if src.is_nan() {
        f32::from_bits(src.to_bits() | 0x0040_0000)
    } else {
        f32::from_bits(X86_DEFAULT_NAN_F32)
    }
}

/// Single-precision `sqrtss` with x86 SSE NaN rules: a NaN argument is
/// quieted and a negative argument gives the x86 default NaN (#1606).
fn sqrtss_x86(x: f32) -> f32 {
    let r = x.sqrt();
    if !r.is_nan() {
        r
    } else if x.is_nan() {
        f32::from_bits(x.to_bits() | 0x0040_0000)
    } else {
        f32::from_bits(X86_DEFAULT_NAN_F32)
    }
}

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

/// Second-order distortion term `delta1` (`delta1`,
/// `adipls/adipack.c/adipls/delta1.d.f:1-118`). Returns `(del1, del1as)`.
#[must_use]
pub fn delta1(
    cs: &[f64; 50],
    x: &[f64],
    y: &[f64],
    aa: &[f64],
    omgrtp: &[f64],
    iy: usize,
    ia: usize,
    nn: usize,
    el: f64,
) -> (Vec<f64>, Vec<f64>) {
    let pi = pi_atan();
    let ell = el * (el + 1.0_f64);
    let oms2 = oms2_single(cs);
    let sqrt_oms2 = sqrtss_x86(oms2);
    let av = |i: usize, n: usize| aa[(n - 1) * ia + i - 1];
    let mut omega = vec![0.0_f64; nn];
    for n in 1..=nn {
        omega[n - 1] = f_div_mesa(omgrtp[n - 1], f64::from(sqrt_oms2));
    }
    let mut dom = vec![0.0_f64; nn];
    derive(x, &omega, &mut dom, nn, 1, 1, 1, 1);
    let mut rho = vec![0.0_f64; nn];
    let mut xi = vec![0.0_f64; nn];
    for n in 1..=nn {
        // delta1.d.o +0x200..+0x251: `aa(5,n)` is the destination.
        rho[n - 1] = f_div_mesa(f_mul_mesa(av(5, n), av(1, n)), 4.0_f64 * pi);
        xi[n - 1] = y[(n - 1) * iy];
    }
    let mut ci = vec![0.0_f64; nn];
    let mut f1 = vec![0.0_f64; nn];
    let mut f2 = vec![0.0_f64; nn];
    if el > SP_1E_6 {
        for n in 1..=nn {
            let i = n - 1;
            let eta = f_div_mesa(y[i * iy + 1], ell);
            let xn = x[i];
            ci[i] = rho[i]
                * (libm_pow(xi[i], 2.0_f64) + libm_pow(eta, 2.0_f64) * ell)
                * libm_pow(xn, 2.0_f64);
            f1[i] = rho[i]
                * omega[i]
                * dom[i]
                * xn
                * xn
                * (xi[i] * xi[i] * xn * (ell - 1.0_f64)
                    / (4.0_f64 * ell - 1.0_f64)
                    - xi[i] * eta * xn * ell / (4.0_f64 * ell - 3.0_f64));
            f2[i] = 2.0_f64 * rho[i] * xn * xn * omega[i] * omega[i]
                / (2.0_f64 * el + 1.0_f64)
                * ((el + 1.0_f64) * (el + 2.0_f64) / (2.0_f64 * el + 3.0_f64)
                    * libm_pow(xi[i] - el * eta, 2.0_f64)
                    + el * (el - 1.0_f64) / (2.0_f64 * el - 1.0_f64)
                        * libm_pow(xi[i] + (el + 1.0_f64) * eta, 2.0_f64));
            if ci[i].is_nan() || f1[i].is_nan() || f2[i].is_nan() {
                (ci[i], f1[i], f2[i]) = delta1_terms_x86(
                    rho[i], xi[i], eta, xn, omega[i], dom[i], el, ell,
                );
            }
        }
    } else {
        for n in 1..=nn {
            let i = n - 1;
            let xn = x[i];
            ci[i] = rho[i] * libm_pow(xi[i], 2.0_f64) * libm_pow(xn, 2.0_f64);
            f1[i] = 0.0;
            f2[i] = f64::from(4.0_f32 / 3.0_f32)
                * rho[i]
                * libm_pow(xi[i], 2.0_f64)
                * libm_pow(xn, 2.0_f64)
                * omega[i]
                * omega[i];
            if ci[i].is_nan() || f2[i].is_nan() {
                (ci[i], f2[i]) =
                    delta1_terms_l0_x86(rho[i], xi[i], xn, omega[i]);
            }
        }
    }
    let mut cint = vec![0.0_f64; nn];
    let mut f1int = vec![0.0_f64; nn];
    let mut f2int = vec![0.0_f64; nn];
    vinta(x, &ci, &mut cint, nn, 1, 1);
    vinta(x, &f1, &mut f1int, nn, 1, 1);
    vinta(x, &f2, &mut f2int, nn, 1, 1);
    let mut del1 = vec![0.0_f64; nn];
    for n in 0..nn {
        f1int[n] = f_div_mesa(
            f_div_mesa(f_div_mesa(f1int[n], cint[n]), omega[n]),
            omega[n],
        );
        f2int[n] = f_div_mesa(
            f_div_mesa(f_div_mesa(f2int[n], cint[n]), omega[n]),
            omega[n],
        );
        // delta1.d.o +0xbcc..+0xbf0: `f2int(n)` is the destination.
        del1[n] = f_add_mesa(f2int[n], f1int[n]);
    }
    let as_val = 2.0_f64 / (2.0_f64 * el + 1.0_f64)
        * ((el + 1.0_f64) * (el + 2.0_f64) / (2.0_f64 * el + 3.0_f64)
            + el * (el - 1.0_f64) / (2.0_f64 * el - 1.0_f64));
    (del1, vec![as_val; nn])
}

/// Persistent `f3int` of [`delta2`] (`dimension f3int(nnmax)` in
/// `adipls/adipack.c/adipls/delta2.d.f:21`).
///
/// `f3int` is 160000 bytes, so gfortran keeps it in static zeroed `.bss`
/// (`f3int.0` in `delta2.d.o`) and ADIPLS is built without
/// `-finit-real=snan`. The first call therefore reads zeros, and every later
/// call reads what the previous call left in it (`#1320`).
#[derive(Debug, Clone, PartialEq)]
pub struct Delta2State {
    f3int: Vec<f64>,
}

impl Default for Delta2State {
    fn default() -> Self {
        Self {
            f3int: vec![0.0_f64; crate::rhs::ADIPLS_NNMAX],
        }
    }
}

/// Second-order distortion term `delta2` (`delta2`,
/// `adipls/adipack.c/adipls/delta2.d.f:1-180`). `xis` has leading dimension
/// 2, `beta` is `common/crot_split/`. Returns `(del2, del2as)`.
///
/// When `dom(nn) /= 0` upstream reads `f3int(n)` at `delta2.d.f:155` without
/// having set it on that call; `state` carries the static array that
/// upstream reads (`#1320`).
pub fn delta2(
    cs: &[f64; 50],
    beta: f64,
    x: &[f64],
    y: &[f64],
    xis: &[f64],
    aa: &[f64],
    omgrtp: &[f64],
    iy: usize,
    ia: usize,
    nn: usize,
    el: f64,
    state: &mut Delta2State,
) -> (Vec<f64>, Vec<f64>) {
    let pi = pi_atan();
    let ell = el * (el + 1.0_f64);
    let freq = f_sqrt_mesa(cs[19]);
    let oms2 = f64::from(oms2_single(cs));
    let av = |i: usize, n: usize| aa[(n - 1) * ia + i - 1];
    let mut dom = vec![0.0_f64; nn];
    derive(x, omgrtp, &mut dom, nn, 1, 1, 1, 1);
    let mut rho = vec![0.0_f64; nn];
    let mut xi = vec![0.0_f64; nn];
    let mut eta = vec![0.0_f64; nn];
    let mut ci = vec![0.0_f64; nn];
    for n in 0..nn {
        // delta2.d.o +0x1ad..+0x1f7: `aa(5,n)` is the destination.
        rho[n] =
            f_div_mesa(f_mul_mesa(av(5, n + 1), av(1, n + 1)), 4.0_f64 * pi);
        xi[n] = y[n * iy];
        eta[n] = f_div_mesa(y[n * iy + 1], ell);
    }
    for n in 0..nn {
        ci[n] = rho[n]
            * (libm_pow(xi[n], 2.0_f64) + libm_pow(eta[n], 2.0_f64) * ell)
            * libm_pow(x[n], 2.0_f64);
        if ci[n].is_nan() {
            ci[n] = ci_x86(rho[n], xi[n], eta[n], x[n], ell);
        }
    }
    let mut f1 = vec![0.0_f64; nn];
    let mut f2 = vec![0.0_f64; nn];
    let mut f3 = vec![0.0_f64; nn];
    let mut f3a = vec![0.0_f64; nn];
    let mut f3b = vec![0.0_f64; nn];
    // `real f4`
    let mut f4 = 0.0_f32;
    let xs1 = |n: usize| xis[2 * n];
    let xs2 = |n: usize| xis[2 * n + 1];
    let dom_nn_zero = dom[nn - 1] == 0.0_f64;
    if dom_nn_zero {
        for n in 0..nn {
            f1[n] = 1.0_f64 / 2.0_f64
                * (-xi[n] * xi[n]
                    + eta[n] * eta[n] * (2.0_f64 - ell)
                    + 4.0_f64 * eta[n] * xi[n])
                * rho[n]
                * x[n]
                * x[n];
            f2[n] = -(xi[n] * xs1(n) + ell * eta[n] * xs2(n))
                * x[n]
                * x[n]
                * rho[n];
            f3a[n] = -4.0_f64
                * rho[n]
                * ((el + 2.0_f64) * libm_pow(xi[n] - el * eta[n], 2.0_f64)
                    / (2.0_f64 * el + 1.0_f64)
                    / (2.0_f64 * el + 3.0_f64)
                    / (el + 1.0_f64)
                    + (el - 1.0_f64)
                        * libm_pow(xi[n] + (el + 1.0_f64) * eta[n], 2.0_f64)
                        / el
                        / (2.0_f64 * el + 1.0_f64)
                        / (2.0_f64 * el - 1.0_f64))
                * x[n]
                * x[n]
                / freq;
            f3b[n] = 2.0_f64
                * rho[n]
                * (xi[n] * xs1(n) + ell * eta[n] * xs2(n)
                    - eta[n] * xs1(n)
                    - xs2(n) * xi[n]
                    - eta[n] * xs2(n))
                * x[n]
                * x[n];
            if f1[n].is_nan()
                || f2[n].is_nan()
                || f3a[n].is_nan()
                || f3b[n].is_nan()
            {
                (f1[n], f2[n], f3a[n], f3b[n]) = delta2_dom0_terms_x86(
                    rho[n],
                    xi[n],
                    eta[n],
                    x[n],
                    xs1(n),
                    xs2(n),
                    el,
                    ell,
                    freq,
                );
            }
            f4 = (beta * beta / 2.0_f64) as f32;
        }
    } else {
        for n in 0..nn {
            let om = omgrtp[n];
            f1[n] = (xi[n]
                * xi[n]
                * (4.0_f64 * om * dom[n] * x[n] / (4.0_f64 * ell - 3.0_f64)
                    - om * om)
                + eta[n] * eta[n] * (2.0_f64 - ell) * om * om
                + eta[n]
                    * xi[n]
                    * (4.0_f64 * om * om
                        + x[n] * om * dom[n] * 6.0_f64
                            / (4.0_f64 * ell - 3.0_f64)))
                * rho[n]
                * x[n]
                * x[n];
            f2[n] =
                (xi[n] * xs1(n) + ell * eta[n] * xs2(n)) * x[n] * x[n] * rho[n];
            f3[n] = (2.0_f64
                * rho[n]
                * om
                * (xi[n] * xs1(n) + ell * eta[n] * xs2(n)
                    - eta[n] * xs1(n)
                    - xs2(n) * xi[n]
                    - eta[n] * xs2(n))
                - 4.0_f64
                    * rho[n]
                    * om
                    * om
                    * ((el + 2.0_f64)
                        / ((2.0_f64 * el + 1.0_f64)
                            * (2.0_f64 * el + 3.0_f64)
                            * (el + 1.0_f64))
                        * (xi[n] - el * eta[n])
                        * (xi[n] - el * eta[n])
                        + (el - 1.0_f64)
                            / (el
                                * (2.0_f64 * el + 1.0_f64)
                                * (2.0_f64 * el - 1.0_f64))
                            * (xi[n] + (el + 1.0_f64) * eta[n])
                            * (xi[n] + (el + 1.0_f64) * eta[n])))
                * x[n]
                * x[n];
            if f1[n].is_nan() || f2[n].is_nan() || f3[n].is_nan() {
                (f1[n], f2[n], f3[n]) = delta2_dom_terms_x86(
                    rho[n],
                    xi[n],
                    eta[n],
                    x[n],
                    xs1(n),
                    xs2(n),
                    om,
                    dom[n],
                    el,
                    ell,
                );
            }
            f4 = (beta * beta / 2.0_f64) as f32;
        }
    }
    let mut cint = vec![0.0_f64; nn];
    let mut f1int = vec![0.0_f64; nn];
    let mut f2int = vec![0.0_f64; nn];
    let mut f3aint = vec![0.0_f64; nn];
    let mut f3bint = vec![0.0_f64; nn];
    vinta(x, &ci, &mut cint, nn, 1, 1);
    vinta(x, &f1, &mut f1int, nn, 1, 1);
    vinta(x, &f2, &mut f2int, nn, 1, 1);
    vinta(x, &f3a, &mut f3aint, nn, 1, 1);
    vinta(x, &f3b, &mut f3bint, nn, 1, 1);
    let mut f4int = 0.0_f32;
    if dom_nn_zero {
        for n in 0..nn {
            f1int[n] = f_div_mesa(f1int[n], cint[n]);
            // delta2.d.o +0x1268..+0x1270: `beta` is the destination.
            f2int[n] = f_mul_mesa(
                f_div_mesa(f_mul_mesa(beta, f2int[n]), cint[n]),
                freq,
            );
            f3aint[n] = f_mul_mesa(
                f_div_mesa(f_div_mesa(f3aint[n], cint[n]), 2.0_f64),
                freq,
            );
            f3bint[n] = f_mul_mesa(
                f_div_mesa(f_div_mesa(f3bint[n], cint[n]), 2.0_f64),
                freq,
            );
            f4int = f4;
            // delta2.d.o +0x134a..+0x136e: `f3bint(n)` is the destination.
            state.f3int[n] = f_add_mesa(f3bint[n], f3aint[n]);
        }
    } else {
        // delta2.d.f:152-157: `f3int(n)` is read from the previous call
        // (or zero on the first one), see `Delta2State`. delta2.d.o
        // +0x13d9..+0x13de: `oms2` is the destination of the product.
        for n in 0..nn {
            let two_c = f_mul_mesa(2.0_f64, cint[n]);
            f1int[n] = f_div_mesa(
                f_div_mesa(
                    f_mul_mesa(oms2, f_div_mesa(f1int[n], two_c)),
                    omgrtp[n],
                ),
                omgrtp[n],
            );
            f2int[n] = f_div_mesa(
                f_div_mesa(
                    f_mul_mesa(
                        oms2,
                        f_div_mesa(f_mul_mesa(f2int[n], beta), two_c),
                    ),
                    omgrtp[n],
                ),
                omgrtp[n],
            );
            state.f3int[n] = f_div_mesa(
                f_div_mesa(
                    f_mul_mesa(oms2, f_div_mesa(state.f3int[n], two_c)),
                    omgrtp[n],
                ),
                omgrtp[n],
            );
            f4int = f4;
        }
    }
    let mut del2 = vec![0.0_f64; nn];
    for n in 0..nn {
        // delta2.d.o +0x155b..+0x15a2: `f4int` is the destination of the
        // last sum.
        del2[n] = f_add_mesa(
            f64::from(f4int),
            f_add_mesa(f_add_mesa(f1int[n], f2int[n]), state.f3int[n]),
        );
    }
    let as_val = 4.0_f64 / (2.0_f64 * el - 1.0_f64) / (2.0_f64 * el + 3.0_f64);
    (del2, vec![as_val; nn])
}

/// `ci(n)` recomputed in the operand order of `delta1.d.o +0x34a..+0x3d8`
/// and `delta2.d.o +0x29f..+0x367`, used only when the native value is NaN
/// so that the x86 SSE NaN that reaches the store is reproduced.
#[cold]
#[inline(never)]
fn ci_x86(rho: f64, xi: f64, eta: f64, x: f64, ell: f64) -> f64 {
    let s = f_add_mesa(
        f_mul_mesa(libm_pow(eta, 2.0_f64), ell),
        libm_pow(xi, 2.0_f64),
    );
    f_mul_mesa(libm_pow(x, 2.0_f64), f_mul_mesa(s, rho))
}

/// `(ci, f1, f2)` of `delta1` for `el > 1e-6` in the operand order of
/// `delta1.d.o +0x34a..+0x77c`; called only when a native value is NaN.
#[cold]
#[inline(never)]
fn delta1_terms_x86(
    rho: f64,
    xi: f64,
    eta: f64,
    x: f64,
    omega: f64,
    dom: f64,
    el: f64,
    ell: f64,
) -> (f64, f64, f64) {
    let ci = ci_x86(rho, xi, eta, x, ell);
    // store at +0x544
    let four_ell = f_mul_mesa(4.0_f64, ell);
    let br = f_sub_mesa(
        f_div_mesa(
            f_mul_mesa(
                f_sub_mesa(ell, 1.0_f64),
                f_mul_mesa(f_mul_mesa(xi, xi), x),
            ),
            f_sub_mesa(four_ell, 1.0_f64),
        ),
        f_div_mesa(
            f_mul_mesa(f_mul_mesa(x, f_mul_mesa(xi, eta)), ell),
            f_sub_mesa(four_ell, 3.0_f64),
        ),
    );
    let pre =
        f_mul_mesa(f_mul_mesa(f_mul_mesa(f_mul_mesa(rho, omega), dom), x), x);
    let f1 = f_mul_mesa(br, pre);
    // store at +0x77c
    let two_el = f_add_mesa(el, el);
    let pa = libm_pow(
        f_add_mesa(f_mul_mesa(eta, f_add_mesa(1.0_f64, el)), xi),
        2.0_f64,
    );
    let ca = f_div_mesa(
        f_mul_mesa(el, f_sub_mesa(el, 1.0_f64)),
        f_sub_mesa(two_el, 1.0_f64),
    );
    let pb = libm_pow(f_sub_mesa(xi, f_mul_mesa(eta, el)), 2.0_f64);
    let cb = f_div_mesa(
        f_mul_mesa(f_add_mesa(1.0_f64, el), f_add_mesa(2.0_f64, el)),
        f_add_mesa(3.0_f64, two_el),
    );
    let pre2 = f_div_mesa(
        f_mul_mesa(
            f_mul_mesa(
                f_mul_mesa(f_mul_mesa(f_add_mesa(rho, rho), x), x),
                omega,
            ),
            omega,
        ),
        f_add_mesa(1.0_f64, two_el),
    );
    let f2 =
        f_mul_mesa(f_add_mesa(f_mul_mesa(pa, ca), f_mul_mesa(pb, cb)), pre2);
    (ci, f1, f2)
}

/// `(ci, f2)` of `delta1` for `el <= 1e-6` in the operand order of
/// `delta1.d.o +0x7e7..+0x925`; called only when a native value is NaN.
#[cold]
#[inline(never)]
fn delta1_terms_l0_x86(rho: f64, xi: f64, x: f64, omega: f64) -> (f64, f64) {
    let pxi = libm_pow(xi, 2.0_f64);
    let ci = f_mul_mesa(libm_pow(x, 2.0_f64), f_mul_mesa(pxi, rho));
    let t = f_mul_mesa(pxi, f_mul_mesa(rho, f64::from(4.0_f32 / 3.0_f32)));
    let f2 = f_mul_mesa(
        omega,
        f_mul_mesa(f_mul_mesa(t, libm_pow(x, 2.0_f64)), omega),
    );
    (ci, f2)
}

/// `xi*xis(1,n) + ell*eta*xis(2,n)` as `delta2.d.o` evaluates it, with
/// `xis(2,n)` and `xi` the destinations.
fn xis_dot_x86(xi: f64, eta: f64, xs1: f64, xs2: f64, ell: f64) -> f64 {
    f_add_mesa(f_mul_mesa(xs2, f_mul_mesa(eta, ell)), f_mul_mesa(xi, xs1))
}

/// The `f3b` bracket of `delta2` in object operand order.
fn xis_bracket_x86(xi: f64, eta: f64, xs1: f64, xs2: f64, ell: f64) -> f64 {
    f_sub_mesa(
        f_sub_mesa(
            f_sub_mesa(
                xis_dot_x86(xi, eta, xs1, xs2, ell),
                f_mul_mesa(xs1, eta),
            ),
            f_mul_mesa(xi, xs2),
        ),
        f_mul_mesa(xs2, eta),
    )
}

/// `(f1, f2, f3a, f3b)` of `delta2` for `dom(nn) = 0` in the operand order
/// of `delta2.d.o` (stores at +0x4da, +0x5ae, +0x803, +0x966); called only
/// when a native value is NaN.
#[cold]
#[inline(never)]
fn delta2_dom0_terms_x86(
    rho: f64,
    xi: f64,
    eta: f64,
    x: f64,
    xs1: f64,
    xs2: f64,
    el: f64,
    ell: f64,
    freq: f64,
) -> (f64, f64, f64, f64) {
    // store at +0x4da
    let s1 = f_add_mesa(
        f_mul_mesa(xi, f_mul_mesa(eta, 4.0_f64)),
        f_sub_mesa(
            f_mul_mesa(f_sub_mesa(2.0_f64, ell), f_mul_mesa(eta, eta)),
            f_mul_mesa(xi, xi),
        ),
    );
    let f1 =
        f_mul_mesa(x, f_mul_mesa(f_mul_mesa(f_mul_mesa(s1, 0.5_f64), rho), x));
    // store at +0x5ae, negated last (`xorpd`)
    let f2 = -f_mul_mesa(
        rho,
        f_mul_mesa(f_mul_mesa(xis_dot_x86(xi, eta, xs1, xs2, ell), x), x),
    );
    // store at +0x803, negated last (`xorpd`)
    let two_el = f_add_mesa(el, el);
    let ta = f_div_mesa(
        f_div_mesa(
            f_div_mesa(
                f_mul_mesa(
                    libm_pow(
                        f_add_mesa(
                            f_mul_mesa(eta, f_add_mesa(1.0_f64, el)),
                            xi,
                        ),
                        2.0_f64,
                    ),
                    f_sub_mesa(el, 1.0_f64),
                ),
                el,
            ),
            f_add_mesa(1.0_f64, two_el),
        ),
        f_sub_mesa(two_el, 1.0_f64),
    );
    let tb = f_div_mesa(
        f_div_mesa(
            f_div_mesa(
                f_mul_mesa(
                    f_add_mesa(2.0_f64, el),
                    libm_pow(f_sub_mesa(xi, f_mul_mesa(eta, el)), 2.0_f64),
                ),
                f_add_mesa(1.0_f64, two_el),
            ),
            f_add_mesa(3.0_f64, two_el),
        ),
        f_add_mesa(1.0_f64, el),
    );
    let f3a = -f_div_mesa(
        f_mul_mesa(
            x,
            f_mul_mesa(
                f_mul_mesa(f_mul_mesa(rho, 4.0_f64), f_add_mesa(ta, tb)),
                x,
            ),
        ),
        freq,
    );
    // store at +0x966
    let f3b = f_mul_mesa(
        x,
        f_mul_mesa(
            f_mul_mesa(
                f_add_mesa(rho, rho),
                xis_bracket_x86(xi, eta, xs1, xs2, ell),
            ),
            x,
        ),
    );
    (f1, f2, f3a, f3b)
}

/// `(f1, f2, f3)` of `delta2` for `dom(nn) /= 0` in the operand order of
/// `delta2.d.o` (stores at +0xc34, +0xcfc, +0x10ab); called only when a
/// native value is NaN.
#[cold]
#[inline(never)]
fn delta2_dom_terms_x86(
    rho: f64,
    xi: f64,
    eta: f64,
    x: f64,
    xs1: f64,
    xs2: f64,
    om: f64,
    dom: f64,
    el: f64,
    ell: f64,
) -> (f64, f64, f64) {
    // store at +0xc34
    let d43 = f_sub_mesa(f_mul_mesa(4.0_f64, ell), 3.0_f64);
    let t3 = f_mul_mesa(
        f_add_mesa(
            f_div_mesa(
                f_mul_mesa(6.0_f64, f_mul_mesa(f_mul_mesa(x, om), dom)),
                d43,
            ),
            f_mul_mesa(f_mul_mesa(om, 4.0_f64), om),
        ),
        f_mul_mesa(eta, xi),
    );
    let t1 = f_mul_mesa(
        f_mul_mesa(xi, xi),
        f_sub_mesa(
            f_div_mesa(
                f_mul_mesa(x, f_mul_mesa(f_mul_mesa(om, 4.0_f64), dom)),
                d43,
            ),
            f_mul_mesa(om, om),
        ),
    );
    let t2 = f_mul_mesa(
        om,
        f_mul_mesa(
            f_mul_mesa(f_mul_mesa(eta, eta), f_sub_mesa(2.0_f64, ell)),
            om,
        ),
    );
    let f1 = f_mul_mesa(
        x,
        f_mul_mesa(f_mul_mesa(f_add_mesa(t3, f_add_mesa(t1, t2)), rho), x),
    );
    // store at +0xcfc
    let f2 = f_mul_mesa(
        rho,
        f_mul_mesa(f_mul_mesa(xis_dot_x86(xi, eta, xs1, xs2, ell), x), x),
    );
    // store at +0x10ab
    let two_el = f_add_mesa(el, el);
    let a = f_add_mesa(f_mul_mesa(eta, f_add_mesa(1.0_f64, el)), xi);
    let b = f_sub_mesa(xi, f_mul_mesa(eta, el));
    let wa = f_mul_mesa(
        f_mul_mesa(
            f_div_mesa(
                f_sub_mesa(el, 1.0_f64),
                f_mul_mesa(
                    f_sub_mesa(two_el, 1.0_f64),
                    f_mul_mesa(el, f_add_mesa(1.0_f64, two_el)),
                ),
            ),
            a,
        ),
        a,
    );
    let wb = f_mul_mesa(
        f_mul_mesa(
            f_div_mesa(
                f_add_mesa(2.0_f64, el),
                f_mul_mesa(
                    f_mul_mesa(
                        f_add_mesa(3.0_f64, two_el),
                        f_add_mesa(1.0_f64, two_el),
                    ),
                    f_add_mesa(1.0_f64, el),
                ),
            ),
            b,
        ),
        b,
    );
    let u = f_mul_mesa(
        f_mul_mesa(f_add_mesa(rho, rho), om),
        xis_bracket_x86(xi, eta, xs1, xs2, ell),
    );
    let v = f_mul_mesa(
        f_add_mesa(wa, wb),
        f_mul_mesa(f_mul_mesa(f_mul_mesa(rho, 4.0_f64), om), om),
    );
    let f3 = f_mul_mesa(x, f_mul_mesa(f_sub_mesa(u, v), x));
    (f1, f2, f3)
}

/// Second-order distortion term `delta3` (`delta3`,
/// `adipls/adipack.c/adipls/delta3.d.f:1-149`). `u` has leading dimension 2.
/// Returns `(del3, del3as_nn)`; upstream only sets `del3as(nn)`.
#[must_use]
pub fn delta3(
    cs: &[f64; 50],
    x: &[f64],
    y: &[f64],
    u: &[f64],
    aa: &[f64],
    omgrtp: &[f64],
    sig: f64,
    iy: usize,
    ia: usize,
    nn: usize,
    el: f64,
) -> (Vec<f64>, f64) {
    let pi = pi_atan();
    let ell = el * (el + 1.0_f64);
    let freq = f_sqrt_mesa(sig);
    let oms2 = f64::from(oms2_single(cs));
    let av = |i: usize, n: usize| aa[(n - 1) * ia + i - 1];
    let mut dpr = vec![0.0_f64; nn];
    let mut rho = vec![0.0_f64; nn];
    let mut xi = vec![0.0_f64; nn];
    let mut eta = vec![0.0_f64; nn];
    let mut q = vec![0.0_f64; nn];
    let mut uu = vec![0.0_f64; nn];
    for n in 0..nn {
        dpr[n] = -(av(1, n + 1) * av(1, n + 1) * av(5, n + 1) * x[n]
            / (4.0_f64 * pi));
        rho[n] = av(1, n + 1) * av(5, n + 1) / (4.0_f64 * pi);
        xi[n] = y[n * iy];
        eta[n] = y[n * iy + 1] / ell;
        q[n] = av(1, n + 1) * libm_pow(x[n], 3.0_f64);
        uu[n] = av(4, n + 1) / x[n];
    }
    uu[0] = 0.0;
    let mut ci = vec![0.0_f64; nn];
    for n in 0..nn {
        // `delta3.d.o` +0x446..+0x486: `eta**2.*ell` is the destination of
        // the sum, which is the destination of `*rho`, and `x**2.` is the
        // destination of the last product; NaN `xi` and `eta` of different
        // payloads meet in the sum (#1606).
        ci[n] = f_mul_mesa(
            libm_pow(x[n], 2.0_f64),
            f_mul_mesa(
                f_add_mesa(
                    f_mul_mesa(libm_pow(eta[n], 2.0_f64), ell),
                    libm_pow(xi[n], 2.0_f64),
                ),
                rho[n],
            ),
        );
    }
    let (mut t1, mut t2, mut t3, mut t4) = (
        vec![0.0_f64; nn],
        vec![0.0_f64; nn],
        vec![0.0_f64; nn],
        vec![0.0_f64; nn],
    );
    let u1 = |n: usize| u[2 * n];
    let u2 = |n: usize| u[2 * n + 1];
    for n in 0..nn {
        let a = |i: usize| av(i, n + 1);
        t1[n] = u2(n) * (dpr[n] * uu[n] - rho[n] * freq * freq) * x[n] * x[n]
            + 2.0_f64 * u1(n) * (dpr[n] * uu[n] + rho[n] * freq * freq) * x[n];
        t1[n] = t1[n] * xi[n] * xi[n];
        t2[n] = f_sub_mesa(
            f_mul_mesa(
                f_mul_mesa(
                    f_mul_mesa(
                        u2(n),
                        f_sub_mesa(
                            f_mul_mesa(ell, rho[n]),
                            f_div_mesa(
                                f_mul_mesa(
                                    f_mul_mesa(f_mul_mesa(freq, freq), rho[n]),
                                    a(2),
                                ),
                                a(1),
                            ),
                        ),
                    ),
                    freq,
                ),
                freq,
            ),
            f_div_mesa(
                f_div_mesa(
                    f_mul_mesa(
                        f_mul_mesa(
                            f_mul_mesa(
                                f_mul_mesa(2.0_f64, u1(n)),
                                libm_pow(freq, 4.0_f64),
                            ),
                            rho[n],
                        ),
                        a(2),
                    ),
                    a(1),
                ),
                x[n],
            ),
        );
        t2[n] = f_mul_mesa(
            f_mul_mesa(f_mul_mesa(f_mul_mesa(t2[n], eta[n]), eta[n]), x[n]),
            x[n],
        );
        t3[n] = f_mul_mesa(
            f_mul_mesa(2.0_f64, u1(n)),
            f_add_mesa(
                f_mul_mesa(f_mul_mesa(2.0_f64, dpr[n]), uu[n]),
                f_mul_mesa(f_mul_mesa(rho[n], freq), freq),
            ),
        );
        t3[n] = f_mul_mesa(
            f_mul_mesa(f_mul_mesa(f_mul_mesa(t3[n], xi[n]), eta[n]), 3.0_f64),
            x[n],
        );
        t4[n] = f_add_mesa(
            f_mul_mesa(f_mul_mesa(f_mul_mesa(u2(n), rho[n]), freq), freq),
            f_mul_mesa(
                f_mul_mesa(
                    f_mul_mesa(
                        f_mul_mesa(
                            u1(n),
                            f_div_mesa(
                                f_mul_mesa(2.0_f64, f_sub_mesa(a(4), a(2))),
                                x[n],
                            ),
                        ),
                        rho[n],
                    ),
                    freq,
                ),
                freq,
            ),
        );
        t4[n] = f_mul_mesa(
            f_mul_mesa(
                f_mul_mesa(f_mul_mesa(f_mul_mesa(t4[n], eta[n]), eta[n]), x[n]),
                x[n],
            ),
            3.0_f64,
        );
    }
    t1[0] = 0.0;
    t2[0] = 0.0;
    t3[0] = 0.0;
    t4[0] = 0.0;
    let mut t1int = vec![0.0_f64; nn];
    let mut t2int = vec![0.0_f64; nn];
    let mut t3int = vec![0.0_f64; nn];
    let mut t4int = vec![0.0_f64; nn];
    let mut cint = vec![0.0_f64; nn];
    vinta(x, &t1, &mut t1int, nn, 1, 1);
    vinta(x, &t2, &mut t2int, nn, 1, 1);
    vinta(x, &t3, &mut t3int, nn, 1, 1);
    vinta(x, &t4, &mut t4int, nn, 1, 1);
    vinta(x, &ci, &mut cint, nn, 1, 1);
    let mut del3 = vec![0.0_f64; nn];
    for n in 0..nn {
        // The object accumulates `t1int + t2int + t3int` in `xmm1` and adds
        // it to `t4int` loaded in `xmm0` (`addsd xmm0, xmm1`, `delta3.d.o`
        // +0xde5), so `t4int` is the destination of the last add and a NaN
        // there wins over a NaN in the partial sum.
        let d = f_add_mesa(
            t4int[n],
            f_add_mesa(f_add_mesa(t1int[n], t2int[n]), t3int[n]),
        );
        // delta3.d.f:126: `-del3(n)/freq/.../omgrtp(n)*oms2` negates the
        // whole product (the reference object ends the chain with `xorpd`
        // on the sign bit), so a NaN from 0/0 at cint(1) = 0 is negated
        // after the division. Each step is one SSE2 scalar instruction in
        // the object's operand order, and the sign flip is an explicit bit
        // xor, so neither the compiler nor the platform decides the NaN bits
        // (#165).
        let mut v = f_div_mesa(d, freq);
        v = f_div_mesa(v, freq);
        v = f_div_mesa(v, 2.0_f64);
        v = f_div_mesa(v, cint[n]);
        v = f_div_mesa(v, omgrtp[n]);
        v = f_div_mesa(v, omgrtp[n]);
        // `cvtss2sd` loads `oms2` into `xmm0` and `mulsd xmm0, xmm1` multiplies
        // by `v`, so `oms2` is the destination (`delta3.d.o` +0xe6f).
        v = f_mul_mesa(oms2, v);
        del3[n] = f64::from_bits(v.to_bits() ^ 0x8000_0000_0000_0000);
    }
    let mut sl = vec![0.0_f64; nn];
    for n in 0..nn {
        sl[n] = f_div_mesa(
            f_mul_mesa(av(1, n + 1), libm_pow(x[n], 2.0_f64)),
            av(2, n + 1),
        );
        t1[n] = f_div_mesa(
            f_mul_mesa(
                f_mul_mesa(
                    f_div_mesa(
                        f_mul_mesa(
                            f_mul_mesa(
                                f_mul_mesa(f64::from(4.0_f32 / 3.0_f32), x[n]),
                                x[n],
                            ),
                            x[n],
                        ),
                        q[n],
                    ),
                    omgrtp[n],
                ),
                omgrtp[n],
            ),
            oms2,
        );
        let sq = f_sqrt_mesa(sl[n]);
        t1[n] = f_div_mesa(t1[n], sq);
        t2[n] = f_div_mesa(1.0_f64, sq);
    }
    t1[0] = 0.0;
    t2[0] = 0.0;
    vinta(x, &t1, &mut t1int, nn, 1, 1);
    vinta(x, &t2, &mut t2int, nn, 1, 1);
    t1int[nn - 1] = f_mul_mesa(
        oms2,
        f_div_mesa(f_div_mesa(t1int[nn - 1], omgrtp[nn - 1]), omgrtp[nn - 1]),
    );
    let del3as_nn = f_div_mesa(t1int[nn - 1], t2int[nn - 1]);
    (del3, del3as_nn)
}

/// Outputs of [`rotker`].
#[derive(Debug, Clone, PartialEq)]
pub struct RotkerOutput {
    /// `beta` of `common/crot_split/`.
    pub beta: f64,
    /// `split(1..=3)` of `common/crot_split/` (`split(4)` is never set).
    pub split: [f64; 3],
    /// Kernel `w(1, 1..nn)`; empty when the routine returns before it.
    pub kernel: Vec<f64>,
    /// Record `(cs, nn, x, kernel)` that upstream writes to `idsrkr`.
    pub record_written: bool,
    /// Updated `cs` (`cs(36) = beta`).
    pub cs: [f64; 50],
}

/// Rotational kernel and splitting (`rotker`,
/// `adipls/adipack.c/adipls/rotker.c.d.f:1-228`).
///
/// `irotkr` is `common/coutpt/` and `omgrtp` is `common/comgrp/`. The
/// `idiag = 1` file writes to units 77 and 78 are not reproduced. When
/// `el < 1.e-6` and `irotkr <= 10` upstream returns with `beta` and `split`
/// untouched; this function returns the supplied `beta_in` and zeros then.
///
/// # Errors
///
/// Propagates [`nrk`] errors from [`uhx`] and [`sph`].
pub fn rotker(
    cs_in: &[f64; 50],
    x: &[f64],
    y: &[f64],
    aa: &[f64],
    omgrtp: &[f64],
    el: f64,
    sig: f64,
    iy: usize,
    ia: usize,
    nn: usize,
    irotkr: i32,
    beta_in: f64,
    delta2_state: &mut Delta2State,
) -> Result<RotkerOutput, AdiplsError> {
    let mut cs = *cs_in;
    let pi = pi_atan();
    let oms2 = oms2_single(&cs);
    let oms = f64::from(sqrtss_x86(oms2));
    let oms2 = f64::from(oms2);
    let mut out = RotkerOutput {
        beta: beta_in,
        split: [0.0; 3],
        kernel: Vec::new(),
        record_written: false,
        cs,
    };
    let (mut del2_nn, mut del3_nn) = (0.0_f64, 0.0_f64);
    let mut ell = 0.0_f64;
    let skip_to_777;
    if el < SP_1E_6 {
        if irotkr > 10 {
            out.beta = 0.0;
            out.split[0] = 0.0;
            if irotkr > 20 {
                skip_to_777 = true;
            } else {
                return Ok(out);
            }
        } else {
            return Ok(out);
        }
    } else {
        skip_to_777 = false;
    }
    let mut u = vec![0.0_f64; 2 * nn];
    let mut xis = vec![0.0_f64; 2 * nn];
    if !skip_to_777 {
        ell = el * (el + 1.0_f64);
        let mut fct = 1.0_f64 - 2.0_f64 / ell;
        let iw = 4_usize;
        let mut w = vec![0.0_f64; iw * nn];
        let wi = |i: usize, n: usize| (n - 1) * iw + i - 1;
        for n in 1..=nn {
            let y1 = y[(n - 1) * iy];
            let y2 = y[(n - 1) * iy + 1];
            w[wi(4, n)] =
                x[n - 1] * x[n - 1] * aa[(n - 1) * ia] * aa[(n - 1) * ia + 4];
            w[wi(3, n)] = y2 * y2 / ell;
            w[wi(1, n)] = w[wi(4, n)] * (y1 * y1 + w[wi(3, n)]);
            w[wi(2, n)] = y1 - y2 / ell;
            w[wi(2, n)] =
                w[wi(4, n)] * (w[wi(2, n)] * w[wi(2, n)] + fct * w[wi(3, n)]);
        }
        for k in 1..=2_usize {
            let k2 = k + 2;
            let a_copy = w.clone();
            vinta(x, &a_copy[k - 1..], &mut w[k2 - 1..], nn, iw, iw);
        }
        let beta = w[wi(4, nn)] / w[wi(3, nn)];
        out.beta = beta;
        fct = 1.0_f64 / w[wi(4, nn)];
        for n in 1..=nn {
            w[wi(1, n)] = fct * w[wi(2, n)];
        }
        cs[35] = beta;
        out.cs = cs;
        out.kernel = (1..=nn).map(|n| w[wi(1, n)]).collect();
        out.record_written = true;
        if irotkr > 10 {
            for n in 1..=nn {
                w[wi(2, n)] = w[wi(1, n)] * omgrtp[n - 1];
            }
            let a_copy = w.clone();
            vinta(x, &a_copy[1..], &mut w[2..], nn, iw, iw);
            out.split[0] = 1.0e6_f64 * beta * w[wi(3, nn)] / (2.0_f64 * pi);
        }
        if irotkr <= 20 {
            return Ok(out);
        }
        uhx(&cs, x, &mut u, aa, omgrtp, ia, nn)?;
        sph(x, y, &mut xis, aa, omgrtp, el, sig, iy, ia, nn)?;
        if el > SP_1E_6 {
            let (del2, _del2as) = delta2(
                &cs,
                beta,
                x,
                y,
                &xis,
                aa,
                omgrtp,
                iy,
                ia,
                nn,
                el,
                delta2_state,
            );
            del2_nn = del2[nn - 1];
            let (del3, _del3as) =
                delta3(&cs, x, y, &u, aa, omgrtp, sig, iy, ia, nn, el);
            del3_nn = del3[nn - 1];
        }
    }
    // label 777
    let (del1, _del1as) = delta1(&cs, x, y, aa, omgrtp, iy, ia, nn, el);
    let freq = f_sqrt_mesa(sig);
    let on = omgrtp[nn - 1];
    let mut split2 = on * on / freq * del1[nn - 1] / oms
        + on * on / oms2 * freq * del3_nn * ell
            / (2.0_f64 * el - 1.0_f64)
            / (2.0_f64 * el + 3.0_f64)
            * oms;
    split2 = split2 * 1.0e6_f64 / (2.0_f64 * pi);
    let mut split3 = on * on / freq * del2_nn / oms
        - on * on / oms2 * freq * del3_nn * 3.0_f64
            / (2.0_f64 * el - 1.0_f64)
            / (2.0_f64 * el + 3.0_f64)
            * oms;
    split3 = split3 * 1.0e6_f64 / (2.0_f64 * pi);
    out.split[1] = split2;
    out.split[2] = split3;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const NAN_A: u64 = 0x7FF8_0000_0000_0001;
    const NAN_B: u64 = 0x7FF8_0000_0000_0002;

    #[test]
    fn delta1_f1_keeps_the_nan_of_the_bracket_not_the_prefactor() {
        // `delta1.d.o` +0x544: the bracket is the destination of the last
        // product, so a NaN `xi` wins over a NaN `rho` on x86.
        let (_, f1, _) = delta1_terms_x86(
            f64::from_bits(NAN_A),
            f64::from_bits(NAN_B),
            0.5,
            0.3,
            1.0,
            0.1,
            2.0,
            6.0,
        );
        assert_eq!(f1.to_bits(), NAN_B);
    }

    #[test]
    fn delta2_f2_with_nan_density_is_negated_after_the_product() {
        // `delta2.d.o` +0x5ae: `xorpd` flips the sign of the stored product,
        // so the quiet NaN carried in `rho` leaves with its sign bit set.
        let (_, f2, _, _) = delta2_dom0_terms_x86(
            f64::from_bits(NAN_A),
            0.2,
            0.5,
            0.3,
            0.1,
            0.4,
            2.0,
            6.0,
            1.5,
        );
        assert_eq!(f2.to_bits(), NAN_A | 0x8000_0000_0000_0000);
    }

    #[test]
    fn oms2_single_zero_mass_and_radius_gives_x86_default_nan_on_every_host() {
        // `cs(2) = cs(3) = 0` makes `0/0` in single precision; MESA's
        // `delta3.d.o` widens the x86 default NaN to `0xFFF8000000000000`
        // (`DN_D3A` row 0 of the gensr oracle, #1606).
        let cs = [0.0_f64; 50];
        let oms2 = oms2_single(&cs);
        assert_eq!(oms2.to_bits(), 0xFFC0_0000);
        assert_eq!(f64::from(oms2).to_bits(), 0xFFF8_0000_0000_0000);
    }

    #[test]
    fn sqrtss_x86_negative_argument_gives_x86_default_nan_on_every_host() {
        assert_eq!(sqrtss_x86(-1.0_f32).to_bits(), 0xFFC0_0000);
        assert_eq!(
            sqrtss_x86(f32::from_bits(0x7FA0_0001)).to_bits(),
            0x7FE0_0001
        );
    }
}
