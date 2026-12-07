// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust ports of the MESA 26.4.1 ADIPLS kernel and gravitational
//! perturbation routines `gm1ker` (`adipls/adipack.c/adipls/gm1ker.n.d.f`)
//! and `gravpo` (`adipls/adipack.c/adipls/gravpo.n.d.f`) (`#171`, `#1301`).
//!
//! `common` blocks become arguments, the unformatted `write(idsgkr)` of
//! `gm1ker` is returned as a [`Gm1kerOutput`], and `write(istdpr, ...)`
//! diagnostics are omitted. `gravpo`'s `ncount` and `nwrt` switches are
//! compile-time `-1` and `0` upstream (`data` statements never changed), so
//! its debug writes never run and are not ported.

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

use spyres_math::intrinsic_pow;

use crate::error::AdiplsError;
use crate::gensr::{derivk, vinta, vintk, zero, DerivkCache, VintkCache};
use crate::postproc::Varcon;
use crate::rhs::{xlmult, XlmultCache};

/// Single-precision `1.e-6` promoted to double (`gm1ker.n.d.f:47`).
const SP_1E_6: f64 = 1.0e-6_f32 as f64;

/// Output of [`gm1ker`]: the contents of the unformatted record
/// `write(idsgkr) cs, nn, (x(n), wrk(1,n), n=1,nn)` (`gm1ker.n.d.f:111`).
#[derive(Debug, Clone, PartialEq)]
pub struct Gm1kerOutput {
    /// `csumma` summary array (`cs(50)`).
    pub cs: [f64; 50],
    /// Number of mesh points.
    pub nn: usize,
    /// Mesh `x(1..nn)`.
    pub x: Vec<f64>,
    /// Gamma-1 kernel `wrk(1, 1..nn)`.
    pub kernel: Vec<f64>,
}

/// Gamma-1 kernel of an oscillation mode (`gm1ker`,
/// `adipls/adipack.c/adipls/gm1ker.n.d.f:1-122`).
///
/// `y` has leading dimension `iy`, `aa` leading dimension `ia`. `el`, `ell`,
/// `els` are from `common/rhsdat/`, `eprufl`, `epsufl` from
/// `common/cprcns/`, `cs` is `common/csumma/` and `varcon` is
/// `common/varcon/` (its `kvarfc` is the persistent `k`). The `elarg` and
/// `npgmkr` print controls are not used.
///
/// # Errors
///
/// [`AdiplsError::Solver`] from `derivk` for a singular fit at an end point.
pub fn gm1ker(
    x: &[f64],
    y: &[f64],
    aa: &[f64],
    sig: f64,
    iy: usize,
    ia: usize,
    nn: usize,
    el: f64,
    ell: f64,
    els: f64,
    epsufl: f64,
    eprufl: f64,
    cs: &[f64; 50],
    varcon: &mut Varcon,
) -> Result<Gm1kerOutput, AdiplsError> {
    let iw = 8_usize;
    let w = |i: usize, n: usize| (n - 1) * iw + i - 1;
    let yv = |i: usize, n: usize| y[(n - 1) * iy + i - 1];
    let av = |i: usize, n: usize| aa[(n - 1) * ia + i - 1];
    let mut wrk = vec![0.0_f64; iw * nn];
    // gm1ker.n.d.f:36
    if varcon.kvarfc < 2 || varcon.kvarfc > 3 {
        varcon.kvarfc = 2;
    }
    let k = varcon.kvarfc;
    // gm1ker.n.d.f:40-41
    let mut cache = DerivkCache::default();
    derivk(x, y, &mut wrk, 1, nn, iy, iw, k as isize, &mut cache)?;
    // gm1ker.n.d.f:46-47
    let mut elli = 0.0_f64;
    if el > SP_1E_6 {
        elli = 1.0_f64 / ell;
    }
    let xlim = intrinsic_pow(epsufl, 1.0_f64 / (1.0_f64 + el));
    wrk[w(1, 1)] = 0.0;
    wrk[w(2, 1)] = 0.0;
    for n in 2..=nn {
        let xx = x[n - 1];
        // gm1ker.n.d.f:62-63
        if (el <= 1.0_f64 || xx >= xlim)
            && yv(1, n).abs() > eprufl
            && av(2, n) != 0.0_f64
        {
            let d1;
            let z2;
            if varcon.ivarf == 2 {
                d1 = av(2, n)
                    * (yv(1, n) - yv(2, n) / (els * av(1, n)) - yv(3, n))
                    / xx;
                z2 = 2.0_f64 * yv(1, n) + xx * (wrk[w(1, n)] - d1);
            } else {
                d1 = wrk[w(1, n)] + (2.0_f64 * yv(1, n) - yv(2, n)) / xx;
                z2 = yv(2, n);
            }
            let qxu = av(1, n) * av(5, n) * xx * xx;
            let z1 = yv(1, n);
            wrk[w(2, n)] = qxu * (z1 * z1 + elli * z2 * z2);
            let xd1 = xx * d1;
            wrk[w(1, n)] = xd1 * xd1 * qxu * av(1, n) / (av(2, n) * av(3, n));
        } else {
            wrk[w(1, n)] = 0.0;
            wrk[w(2, n)] = 0.0;
        }
    }
    // gm1ker.n.d.f:92-93
    wrk[w(3, 1)] = 0.0;
    wrk[w(7, 1)] = (el + 1.0_f64) * yv(1, 1);
    let a_copy = wrk.clone();
    let mut vcache = VintkCache::default();
    vintk(
        x,
        &a_copy[1..],
        &mut wrk[2..],
        1,
        nn,
        iw,
        iw,
        k as isize,
        &mut vcache,
    );
    // gm1ker.n.d.f:102-107
    let gmkfct = 1.0_f64 / (2.0_f64 * sig * wrk[w(3, nn)]);
    for n in 1..=nn {
        wrk[w(1, n)] *= gmkfct;
    }
    Ok(Gm1kerOutput {
        cs: *cs,
        nn,
        x: x[..nn].to_vec(),
        kernel: (1..=nn).map(|n| wrk[w(1, n)]).collect(),
    })
}

/// Outputs of [`gravpo`] besides the filled `yp`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GravpoOutput {
    /// Frequency correction `dsig`.
    pub dsig: f64,
    /// `-1` when `nsr - nc` is not a multiple of `iasn`, else unchanged `0`.
    pub icry: i32,
}

/// Perturbation to the gravitational potential and frequency correction for
/// a mode on an `iasn`-thinned mesh (`gravpo`,
/// `adipls/adipack.c/adipls/gravpo.n.d.f:1-194`).
///
/// `data` is `data(8)`, `yp` has leading dimension `iyp` and only row 1 is
/// written. `el`, `ell`, `els` are `common/rhsdat/` and `eprufl` is from
/// `common/cprcns/`. On the error `icry = -1` return `dsig` is unset
/// upstream and returned as `0`.
pub fn gravpo(
    x: &[f64],
    y: &[f64],
    data: &[f64; 8],
    aa: &[f64],
    iy: usize,
    ia: usize,
    nn: usize,
    iasn: usize,
    yp: &mut [f64],
    iyp: usize,
    el: f64,
    ell: f64,
    els: f64,
    eprufl: f64,
    xcache: &mut XlmultCache,
) -> GravpoOutput {
    let iw = 8_usize;
    let nc: usize = if x[0] == 0.0_f64 { 2 } else { 1 };
    let nsr = if data[6] < 0.0_f64 { nn } else { nn - 1 };
    // gravpo.n.d.f:50-68
    if (nsr as i64 - nc as i64) % iasn as i64 != 0 {
        return GravpoOutput {
            dsig: 0.0,
            icry: -1,
        };
    }
    let (nn1, nn2);
    if iasn == 1 {
        nn1 = nn;
        nn2 = nn;
    } else if data[6] < 0.0_f64 {
        nn1 = (nn - nc) / iasn + nc;
        nn2 = nn1;
    } else {
        nn1 = (nsr - nc) / iasn + nc;
        nn2 = nn1 + 1;
    }
    let w = |i: usize, n: usize| (n - 1) * iw + i - 1;
    let yv = |i: usize, n: usize| y[(n - 1) * iy + i - 1];
    let av = |i: usize, n: usize| aa[(n - 1) * ia + i - 1];
    let mut wrk = vec![0.0_f64; iw * nn2.max(nn)];
    let mut x1 = vec![0.0_f64; nn2.max(nn) + 1];
    let mut x2 = vec![0.0_f64; nn2.max(nn) + 1];
    zero(&mut wrk, 8 * nn2);
    let icxm = i32::from(el > 10.0_f64);
    // gravpo.n.d.f:91-99
    for n1 in 2..=nn1 {
        let n = iasn * (n1 - nc) + nc;
        let xx = x[n - 1];
        let d = (av(4, n) * yv(1, n) + av(2, n) / (av(1, n) * els) * yv(2, n))
            * av(1, n)
            * av(5, n)
            * av(10, n)
            / xx;
        x1[n1 - 1] = xx;
        wrk[w(1, n1)] = d;
        wrk[w(3, n1)] = xlmult(d, xx, el + 2.0_f64, icxm, xcache).0;
    }
    x1[0] = x[0];
    wrk[w(1, 1)] = 0.0;
    wrk[w(3, 1)] = 0.0;
    if nn1 < nn2 {
        x1[nn2 - 1] = 1.0;
    }
    // vinta(x1, wrk(3,1), wrk(2,1), nn2, iw, iw)
    let a_copy = wrk.clone();
    vinta(&x1, &a_copy[2..], &mut wrk[1..], nn2, iw, iw);
    let elli = 1.0_f64 / ell;
    // gravpo.n.d.f:119-132
    for n1 in 2..=nn1 {
        let n = iasn * (n1 - nc) + nc;
        let xx = x[n - 1];
        let mut y1 = yv(1, n) * xx;
        let mut y2 = yv(2, n) * xx;
        if !(y1.abs() > eprufl) {
            y1 = 0.0;
            y2 = 0.0;
        }
        wrk[w(6, n1)] =
            av(1, n) * av(5, n) * av(10, n) * (y1 * y1 + y2 * y2 * elli);
        let ww1 = xlmult(wrk[w(1, n1)], xx, 1.0_f64 - el, icxm, xcache).0;
        wrk[w(7, n1)] = wrk[w(2, n1)] * ww1;
        let ns1 = nn2 + 1 - n1;
        wrk[w(8, ns1)] = -ww1;
        x2[ns1 - 1] = xx;
    }
    if nn1 < nn2 {
        x2[0] = 1.0;
    }
    wrk[w(6, 1)] = 0.0;
    wrk[w(7, 1)] = 0.0;
    wrk[w(8, nn2)] = 0.0;
    x2[nn2 - 1] = 0.0;
    // gravpo.n.d.f:156-158
    for k in 3..=4 {
        let a_copy = wrk.clone();
        vinta(&x1, &a_copy[k + 2..], &mut wrk[k - 1..], nn2, iw, iw);
    }
    let a_copy = wrk.clone();
    vinta(&x2, &a_copy[7..], &mut wrk[4..], nn2, iw, iw);
    // gravpo.n.d.f:160-164
    let el21 = 2.0_f64 * el + 1.0_f64;
    let akv = wrk[w(4, nn2)];
    let uz = av(5, nn) * yv(1, nn);
    let aks = uz * uz - 2.0_f64 * uz * wrk[w(2, nn1)];
    let dsig = -(2.0_f64 * akv + aks) / (wrk[w(3, nn1)] * el21);
    yp[0] = 0.0;
    for n1 in 2..=nn2 {
        let n = nn.min(iasn * (n1 - nc) + nc);
        let xx = x1[n1 - 1];
        let ww1 = xlmult(
            uz + wrk[w(5, nn2 + 1 - n1)],
            xx,
            el - 1.0_f64,
            icxm,
            xcache,
        )
        .0;
        let ww2 = xlmult(wrk[w(2, n1)], xx, -el - 2.0_f64, icxm, xcache).0;
        yp[(n - 1) * iyp] = (ww1 + ww2) / (el21 * av(1, n));
    }
    GravpoOutput { dsig, icry: 0 }
}
