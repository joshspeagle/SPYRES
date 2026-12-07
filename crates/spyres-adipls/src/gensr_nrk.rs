// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust port of MESA 26.4.1 ADIPLS `nrk` and `nrke`, the Newton-Raphson
//! -Kantorovich boundary-value solver for linear and non-linear systems
//! (`adipls/adipack.c/gensr/nrk.d.f`, `#171`, `#1301`).
//!
//! Upstream passes slices of the `common/work/` array to `nrke`; several
//! dummy arguments overlay the same storage (`g`, `gst` and `eb` share
//! `w(lg)`; `gd` is the first plane of `gp`; `gs` and `p` share `w(lp)`), and
//! those overlays are semantic. This port keeps one workspace `Vec` and the
//! same offsets. `write` diagnostics are not reproduced; every error exit sets
//! `v[0] = 0` like upstream.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::comparison_chain,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::cast_lossless
)]

use spyres_math::intrinsic_log10;

use crate::error::AdiplsError;
use crate::gensr::leqsd;

/// Single-precision constant `1.0e-10` promoted to double (`nrk.d.f:529` and `nrk.d.f:563`).
const SP_1E_10: f64 = 1.0e-10_f32 as f64;

/// Boundary-condition callback of `nrk`:
/// `bc(x1, xn, y1, yn, zk, ap, aq, g, gs, ia, ib, nn)`.
pub type NrkBc<'a> = dyn FnMut(
        f64,
        f64,
        &[f64],
        &[f64],
        &[f64],
        &[f64],
        &[f64],
        &mut [f64],
        &mut [f64],
        usize,
        usize,
        usize,
    ) + 'a;

/// Right-hand-side callback of `nrk`:
/// `rhs(x, y, zk, ap, aq, f, fd, h, d, ia, i)`.
pub type NrkRhs<'a> = dyn FnMut(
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
    ) + 'a;

/// Offsets (0-based) of the arrays inside the `nrk` workspace, from
/// `nrk.d.f:79-88`.
#[derive(Clone, Copy)]
struct Layout {
    ii: usize,
    ik: usize,
    ik1: usize,
    kid: usize,
    ip: usize,
    off_f: usize,
    off_h: usize,
    off_fd: usize,
    off_hd: usize,
    off_g: usize,
    off_gp: usize,
    off_a: usize,
    off_d: usize,
    off_p: usize,
    iwork: usize,
}

impl Layout {
    fn new(ii: usize, kk: usize, ka: usize, ki: usize, nn: usize) -> Self {
        let ik = ii + kk;
        let ik1 = ik + 1;
        let ikka1 = ik + 1 - ka;
        let ip = ii * ikka1;
        let ipn = ip * nn;
        let iiik = ii * ik;
        let iiik1 = ii + ik1;
        let kid = if ki == 0 { 1 } else { ki };
        // lq = 1 (offset 0)
        let off_f = ip;
        let off_h = off_f + ii + ii;
        let off_fd = off_h + kid;
        let off_hd = off_fd + iiik + iiik;
        let off_g = off_hd + ki * ik1;
        let off_gp = off_g + ik1;
        let off_a = off_gp + 2 * ik1 * ik1;
        let off_d = off_a + ii * iiik1;
        let off_p = off_d + iiik + ii;
        Self {
            ii,
            ik,
            ik1,
            kid,
            ip,
            off_f,
            off_h,
            off_fd,
            off_hd,
            off_g,
            off_gp,
            off_a,
            off_d,
            off_p,
            iwork: off_p + ipn,
        }
    }
    // q(ii, ikka1)
    fn q(&self, i: usize, j: usize) -> usize {
        (j - 1) * self.ii + i - 1
    }
    fn f(&self, i: usize, k: usize) -> usize {
        self.off_f + (k - 1) * self.ii + i - 1
    }
    fn fd(&self, i: usize, j: usize, k: usize) -> usize {
        self.off_fd + ((k - 1) * self.ik + j - 1) * self.ii + i - 1
    }
    fn h(&self, i: usize) -> usize {
        self.off_h + i - 1
    }
    fn hd(&self, ig: usize, j: usize) -> usize {
        self.off_hd + (j - 1) * self.kid + ig - 1
    }
    // g, gst and eb all start at w(lg).
    fn g(&self, i: usize) -> usize {
        self.off_g + i - 1
    }
    // gd(ik1, ik1) is the first plane of gp.
    fn gd(&self, i: usize, j: usize) -> usize {
        self.off_gp + (j - 1) * self.ik1 + i - 1
    }
    fn gp(&self, i: usize, j: usize, k: usize) -> usize {
        self.off_gp + ((k - 1) * self.ik1 + j - 1) * self.ik1 + i - 1
    }
    fn a(&self, i: usize, j: usize) -> usize {
        self.off_a + (j - 1) * self.ii + i - 1
    }
    fn d(&self, i: usize, j: usize) -> usize {
        self.off_d + (j - 1) * self.ii + i - 1
    }
    // gs(ik, ik1, 2) shares w(lp) with p.
    fn gs(&self, i: usize, j: usize, k: usize) -> usize {
        self.off_p + ((k - 1) * self.ik1 + j - 1) * self.ik + i - 1
    }
    fn p(&self, i: usize) -> usize {
        self.off_p + i - 1
    }
    fn _ip(&self) -> usize {
        self.ip
    }
}

/// Newton-Raphson-Kantorovich boundary-value solver (`nrk`,
/// `adipls/adipack.c/gensr/nrk.d.f:1-125`).
///
/// `nrkwsp` is `common/nrkchk/nrkwsp`: when positive and smaller than the
/// workspace `nrk` needs, the call sets `v[0] = 0` and returns, as upstream.
/// Otherwise the workspace is allocated here.
///
/// # Errors
///
/// See [`nrke`].
pub fn nrk(
    x: &[f64],
    y: &mut [f64],
    zk: &mut [f64],
    ap: &[f64],
    aq: &[f64],
    rhs: &mut NrkRhs<'_>,
    bc: &mut NrkBc<'_>,
    dims: NrkDims,
    ucy: f64,
    ea: &mut [f64],
    det: &mut f64,
    v: &mut [usize],
    nrkwsp: usize,
) -> Result<(), AdiplsError> {
    let lay = Layout::new(dims.ii, dims.kk, dims.ka, dims.ki, dims.nn);
    // nrk.d.f:97-106
    if nrkwsp > 0 && nrkwsp < lay.iwork {
        v[0] = 0;
        return Ok(());
    }
    let mut w = vec![0.0_f64; lay.iwork.max(lay.off_p + 2 * lay.ik * lay.ik1)];
    nrke(x, y, zk, ap, aq, rhs, bc, dims, ucy, ea, det, v, &mut w)
}

/// Integer dimensions of an `nrk` call.
#[derive(Clone, Copy, Debug)]
pub struct NrkDims {
    /// Number of first-order equations.
    pub ii: usize,
    /// Number of eigenvalue-like parameters.
    pub kk: usize,
    /// Number of boundary conditions at the first point.
    pub ka: usize,
    /// Number of boundary conditions at the second point.
    pub kb: usize,
    /// Number of integral conditions.
    pub ki: usize,
    /// Number of mesh points.
    pub nn: usize,
    /// Leading dimension of `y` and `ea`.
    pub id: usize,
}

/// Core of `nrk` (`nrke`, `adipls/adipack.c/gensr/nrk.d.f:126-655`).
///
/// `w` is the workspace laid out by `nrk`. `ea(id, 3)` returns error
/// estimates, `det` the log determinant and `v` the permutation (a zero
/// first entry on return reports failure, as upstream).
///
/// # Errors
///
/// [`AdiplsError::Solver`] for `ka = 0`, where upstream label 48 reads the
/// unset `err` (`nrk.d.f:251-258`, `#1320`).
pub fn nrke(
    x: &[f64],
    y: &mut [f64],
    zk: &mut [f64],
    ap: &[f64],
    aq: &[f64],
    rhs: &mut NrkRhs<'_>,
    bc: &mut NrkBc<'_>,
    dims: NrkDims,
    ucy: f64,
    ea: &mut [f64],
    det: &mut f64,
    v: &mut [usize],
    w: &mut [f64],
) -> Result<(), AdiplsError> {
    let NrkDims {
        ii,
        kk,
        ka,
        kb,
        ki,
        nn,
        id,
    } = dims;
    let lay = Layout::new(ii, kk, ka, ki, nn);
    let ik = lay.ik;
    let ik1 = lay.ik1;
    let ikka1 = ik + 1 - ka;
    let ip = lay.ip;
    let kab = ka + kb;
    let kap = ik as i64 - ki as i64;
    let ika = ii as i64 - ka as i64;
    let ikka = ik as i64 - ka as i64;
    let kp = kap - kab as i64;
    let kip = ki as i64 + kp;
    let n1 = nn - 1;
    let i1 = ii + 1;
    let kab1 = kab + 1;
    let ka1 = ka + 1;
    // nrk.d.f:180-186
    if !(ka <= ii && kp >= 0) {
        v[0] = 0;
        return Ok(());
    }
    let kap = kap as usize;
    let ika = ika as usize;
    let ikka = ikka as usize;
    let kp = kp as usize;
    let kap1_unused = kap + 1;
    let _ = kap1_unused;
    let yi = |i: usize, n: usize| (n - 1) * id + i - 1;
    let ei = |i: usize, c: usize| (c - 1) * id + i - 1;
    // nrk.d.f:191-198
    let mut iv_set = false;
    for i in 1..=ii {
        if v[i - 1] > 0 {
            continue;
        }
        iv_set = true;
        v[i - 1] = i;
    }
    let _ = iv_set;
    // nrk.d.f:201-202
    let r = x[nn - 1] - x[0];
    if r == 0.0_f64 {
        v[0] = 0;
        return Ok(());
    }
    // nrk.d.f:209-218
    for j in 1..=ik {
        for i in 1..=ii {
            w[lay.fd(i, j, 1)] = 0.0;
        }
        for k in 1..=2 {
            for i in 1..=kap {
                w[lay.gs(i, j, k)] = 0.0;
            }
        }
        if ki != 0 {
            for ig in 1..=ki {
                w[lay.d(ig, j)] = 0.0;
            }
        }
    }
    // nrk.d.f:226-227: bc then rhs at the first point
    call_bc(&lay, w, x, y, id, nn, zk, ap, aq, bc, ik, ik1);
    call_rhs(&lay, w, x[0], &y[0..], zk, ap, aq, rhs, 1, 1, ii, 1, false);
    // nrk.d.f:233-243
    for i in 1..=ik {
        let iv = if i <= ii { v[i - 1] } else { i };
        for j in 1..=kap {
            for k in 1..=2 {
                w[lay.gp(j, i, k)] = w[lay.gs(j, iv, k)];
            }
        }
        if kab != 0 {
            for j in 1..=kab {
                w[lay.gd(j, i)] += w[lay.gp(j, i, 2)];
            }
        }
        w[lay.gd(i, ik1)] = w[lay.g(i)];
    }
    if !(kp == 0 || kk == 0) {
        for is in kab1..=kap {
            for j in i1..=ik {
                w[lay.gd(is, j)] += w[lay.gp(is, j, 2)];
            }
        }
    }
    let mut detsgn = 1.0_f64;
    let mut err: f64;
    if ka == 0 {
        *det = 0.0;
        return Err(AdiplsError::Solver {
            routine: "nrke",
            message: "ka = 0 reaches label 48 with err unset (nrk.d.f:251-258, #1320)"
                .to_string(),
        });
    }
    // nrk.d.f:255-258
    {
        let split = ka * ik1;
        let (aa, bb) = w[lay.off_gp..].split_at_mut(split);
        err = leqsd(aa, bb, ka, ikka1, ik1, ik1);
    }
    if err < 0.0 {
        detsgn = -detsgn;
    } else if err == 0.0 {
        v[0] = 0;
        return Ok(());
    }
    *det = intrinsic_log10(err.abs());
    let mut hn = (x[1] - x[0]) / 6.0_f64;
    let mut hn1 = (x[2] - x[1]) / 6.0_f64;
    let (mut ah, mut ah1, mut ah2) = (0.0_f64, 0.0_f64, 0.0_f64);
    if ki != 0 {
        let wa = hn + hn1;
        let wb = hn - hn1;
        let wd = wa / hn;
        ah = wd * (hn + wb);
        ah1 = wa * wa * wd / hn1;
        ah2 = wa * (hn1 - wb) / hn1;
        for ig in 1..=ki {
            w[lay.hd(ig, ik1)] = w[lay.h(ig)];
            for i in 1..=ik {
                let iv = if i <= ii { v[i - 1] } else { i };
                w[lay.hd(ig, i)] = w[lay.d(ig, iv)];
            }
        }
    }
    // nrk.d.f:282-295
    if ka != 0 {
        for nu in ka1..=ik1 {
            let j = (nu - ka - 1) * ii + ika;
            for ial in 1..=ka {
                let wd = -w[lay.gd(ial, nu)];
                w[lay.q(ika + ial, nu - ka)] = wd;
                w[lay.p(ial + j)] = wd;
            }
            if kp != 0 {
                for is in kab1..=kap {
                    let mut wd = 0.0_f64;
                    for ial in 1..=ka {
                        wd -= w[lay.gd(is, ial)] * w[lay.gd(ial, nu)];
                    }
                    w[lay.gd(is, nu)] = wd + w[lay.gd(is, nu)];
                }
            }
        }
    }
    // nrk.d.f:297-305
    if ki != 0 {
        for nu in ka1..=ik1 {
            for ig in 1..=ki {
                let mut wd = 0.0_f64;
                if ka != 0 {
                    for ial in 1..=ka {
                        wd -= w[lay.hd(ig, ial)] * w[lay.gd(ial, nu)];
                    }
                }
                w[lay.gd(ig + kap, nu)] = ah * (wd + w[lay.hd(ig, nu)]);
            }
        }
    }
    let mut in_ = 1_usize;
    let mut in1 = 2_usize;
    // nrk.d.f:316-457 main sweep
    for n in 1..=n1 {
        let np1 = n + 1;
        let dx = 3.0_f64 * hn;
        if r * dx <= 0.0 {
            v[0] = 0;
            return Ok(());
        }
        hn = hn1;
        if n + 3 <= nn {
            hn1 = (x[n + 2] - x[n + 1]) / 6.0_f64;
        }
        if ki != 0 {
            if n == n1 {
                ah = ah2;
            } else if in_ == 1 || np1 == n1 {
                ah = ah1;
                if n as i64 == nn as i64 - 3 {
                    let wa = hn + hn1;
                    let wb = 3.0_f64 * hn + hn1;
                    ah -= hn1 * hn1 * hn1 / (hn * wa);
                    ah1 = hn1 * wb / hn + ah2;
                    ah2 = hn1 * (wb + hn1) / wa;
                }
            } else {
                let wa = hn + hn1;
                let wb = hn - hn1;
                let wd = wa / hn;
                ah = wd * (hn + wb) + ah2;
                ah2 = wa / hn1;
                ah1 = wa * wd * ah2;
                ah2 *= hn1 - wb;
            }
        }
        // label 90
        for i in 1..=ik {
            for j in 1..=ii {
                w[lay.fd(j, i, in1)] = 0.0;
            }
            for ig in 1..=ki {
                w[lay.d(ig, i)] = 0.0;
            }
        }
        call_rhs(
            &lay,
            w,
            x[np1 - 1],
            &y[yi(1, np1)..],
            zk,
            ap,
            aq,
            rhs,
            in1,
            in1,
            ii,
            np1,
            true,
        );
        let mut gst = vec![0.0_f64; ii];
        for i in 1..=ii {
            gst[i - 1] = y[yi(v[i - 1], n)] - y[yi(v[i - 1], np1)];
            w[lay.g(i)] = gst[i - 1];
        }
        if ki != 0 {
            for i in 1..=ik {
                let iv = if i <= ii { v[i - 1] } else { i };
                for ig in 1..=ki {
                    w[lay.hd(ig, i)] = w[lay.d(ig, iv)];
                }
            }
        }
        // label 100
        for i in 1..=ii {
            for j in 1..=ii {
                w[lay.a(i, j)] = dx * w[lay.fd(v[i - 1], v[j - 1], in_)];
                w[lay.d(i, j)] = dx * w[lay.fd(v[i - 1], v[j - 1], in1)];
            }
            w[lay.a(i, i)] += 1.0_f64;
            w[lay.d(i, i)] -= 1.0_f64;
            for k in i1..=ik {
                w[lay.d(i, k)] = dx
                    * (w[lay.fd(v[i - 1], k, in_)]
                        + w[lay.fd(v[i - 1], k, in1)]);
            }
            w[lay.d(i, ik1)] = dx
                * (w[lay.f(v[i - 1], in_)] + w[lay.f(v[i - 1], in1)])
                + w[lay.g(i)];
            if ka != 0 {
                for m in i1..=ik1 {
                    let mut wd = 0.0_f64;
                    for ial in 1..=ka {
                        wd += w[lay.a(i, ial)] * w[lay.q(ika + ial, m - ka)];
                    }
                    w[lay.d(i, m)] += wd;
                }
                if ika != 0 {
                    for j in 1..=ika {
                        let mut wd = 0.0_f64;
                        for ial in 1..=ka {
                            wd += w[lay.a(i, ial)] * w[lay.q(ika + ial, j)];
                        }
                        w[lay.a(i, j + ka)] = wd + w[lay.a(i, j + ka)];
                    }
                }
            }
            for m in 1..=ik1 {
                w[lay.a(i, ii + m)] = w[lay.d(i, m)];
            }
        }
        // label 110: leqsd(a(1,ka1), d(1,ka1), ii, ikka1, ii, ii)
        {
            let a0 = lay.a(1, ka1);
            let d0 = lay.d(1, ka1);
            let (lo, hi) = w.split_at_mut(lay.off_d);
            err = leqsd(
                &mut lo[a0..],
                &mut hi[d0 - lay.off_d..],
                ii,
                ikka1,
                ii,
                ii,
            );
        }
        if err < 0.0 {
            detsgn = -detsgn;
        } else if err == 0.0 {
            v[0] = 0;
            return Ok(());
        }
        let k = n * ip;
        *det += intrinsic_log10(err.abs());
        for nu in ka1..=ik1 {
            let j = (nu - ka - 1) * ii + k;
            for i in 1..=ii {
                let wd = -w[lay.d(i, nu)];
                w[lay.q(i, nu - ka)] = wd;
                w[lay.p(i + j)] = wd;
            }
        }
        // label 120
        if !(kip == 0 || ika == 0) {
            for is in kab1..=ik {
                for nu in ka1..=ik1 {
                    let mut wd = 0.0_f64;
                    for ib in ka1..=ii {
                        wd -= w[lay.gd(is, ib)] * w[lay.d(ib - ka, nu)];
                    }
                    if nu <= ii {
                        w[lay.g(nu - ka)] = wd;
                    } else {
                        w[lay.g(nu - ka)] = wd + w[lay.gd(is, nu)];
                    }
                }
                for nu in ka1..=ik1 {
                    w[lay.gd(is, nu)] = w[lay.g(nu - ka)];
                }
            }
        }
        // label 125
        if ki != 0 {
            for ig in 1..=ki {
                w[lay.hd(ig, ik1)] = w[lay.h(ig)];
                for nu in ka1..=ik1 {
                    let mut wd = 0.0_f64;
                    if ka != 0 {
                        for ial in 1..=ka {
                            wd -= w[lay.hd(ig, ial)] * w[lay.d(ika + ial, nu)];
                        }
                    }
                    w[lay.gd(ig + kap, nu)] += ah * (wd + w[lay.hd(ig, nu)]);
                }
            }
        }
        std::mem::swap(&mut in_, &mut in1);
    }
    // label 200
    let mut flip_and_add = ka == ik;
    if !flip_and_add {
        if kp != 0 {
            for is in kab1..=kap {
                for nu in ka1..=ik1 {
                    let mut wd = 0.0_f64;
                    for ial in 1..=ka1 {
                        wd -= w[lay.gp(is, ial, 2)] * w[lay.d(ika + ial, nu)];
                    }
                    w[lay.gd(is, nu)] += wd;
                }
                for ia in ka1..=ii {
                    w[lay.gd(is, ia)] += w[lay.gp(is, ia, 2)];
                }
            }
        }
        if ka != 0 && kb != 0 {
            for m in ka1..=kab {
                for nu in ka1..=ik1 {
                    let mut wd = 0.0_f64;
                    for ial in 1..=ka {
                        wd -= w[lay.gd(m, ial)] * w[lay.d(ika + ial, nu)];
                    }
                    w[lay.gd(m, nu)] = wd + w[lay.gd(m, nu)];
                }
            }
        }
        if ikka == 0 {
            flip_and_add = true;
        } else {
            let a0 = lay.gd(ka1, ka1);
            let b0 = lay.gd(ka1, ik1);
            let (lo, hi) = w.split_at_mut(lay.gd(1, ik1));
            err = leqsd(
                &mut lo[a0..],
                &mut hi[b0 - lay.gd(1, ik1)..],
                ikka,
                1,
                ik1,
                ikka,
            );
            if err < 0.0 {
                flip_and_add = true;
            } else if err == 0.0 {
                v[0] = 0;
                return Ok(());
            }
        }
    }
    if flip_and_add {
        detsgn = -detsgn;
    }
    *det += intrinsic_log10(err.abs());
    w[lay.gd(ik1, ik1)] = -1.0;
    w[lay.gd(ik1, 1)] = -1.0;
    // label 300
    let mut eb = vec![0.0_f64; ii + 1];
    for i in 1..=ii {
        for j in 1..=3 {
            ea[ei(i, j)] = 0.0;
        }
    }
    if kk != 0 {
        for k in 1..=kk {
            let wd = w[lay.gd(ii + k, ik1)];
            w[lay.gd(ii + k, 1)] = wd;
            zk[k - 1] -= ucy * wd;
        }
    }
    if ka < ii {
        for ia in ka1..=ii {
            let wa = w[lay.gd(ia, ik1)].abs();
            let mut wd = y[yi(v[ia - 1], nn)];
            wd -= ucy * w[lay.gd(ia, ik1)];
            let wb = wd.abs();
            ea[ei(v[ia - 1], 1)] = wa;
            eb[ia - 1] = wb;
            if !(wb < SP_1E_10) {
                ea[ei(v[ia - 1], 2)] = wa / wb;
                ea[ei(v[ia - 1], 3)] = f64::from(nn as f32);
            }
            y[yi(v[ia - 1], nn)] = wd;
        }
    }
    // label 320
    let mut in_ = 1_usize;
    let mut in1 = ik1;
    for m in 1..=nn {
        let n = nn + 1 - m;
        let np1 = ip * (n - 1);
        for i in 1..=ii {
            let (j, k);
            if i > ika {
                j = i - ika;
                k = n;
            } else {
                if n < 2 {
                    continue;
                }
                k = n - 1;
                j = i + ka;
            }
            let mut wd = 0.0_f64;
            let ia = i + np1;
            for nu in ka1..=ik1 {
                wd += w[lay.p(ia + (nu - ka - 1) * ii)] * w[lay.gd(nu, in1)];
            }
            let wa = wd.abs();
            let mut wb = y[yi(v[j - 1], k)] - ucy * wd;
            y[yi(v[j - 1], k)] = wb;
            wb = wb.abs();
            ea[ei(v[j - 1], 1)] += wa;
            eb[j - 1] += wb;
            if !(wb < SP_1E_10) {
                wb = wa / wb;
            }
            if !(wb < ea[ei(v[j - 1], 2)]) {
                ea[ei(v[j - 1], 2)] = wb;
                ea[ei(v[j - 1], 3)] = f64::from(k as f32);
            }
            if i <= ika {
                w[lay.gd(j, in_)] = wd;
            }
        }
        std::mem::swap(&mut in_, &mut in1);
    }
    for i in 1..=ii {
        ea[ei(v[i - 1], 1)] /= eb[i - 1];
    }
    if detsgn < 0.0 {
        *det *= 1.0e10_f32 as f64;
    }
    Ok(())
}

/// `call bc(x(1), x(nn), y, y(1,nn), zk, ap, aq, g, gs, ia, ib, nn)`.
fn call_bc(
    lay: &Layout,
    w: &mut [f64],
    x: &[f64],
    y: &[f64],
    id: usize,
    nn: usize,
    zk: &[f64],
    ap: &[f64],
    aq: &[f64],
    bc: &mut NrkBc<'_>,
    ia: usize,
    ib: usize,
) {
    let (lo, hi) = w.split_at_mut(lay.off_p);
    bc(
        x[0],
        x[nn - 1],
        y,
        &y[(nn - 1) * id..],
        zk,
        ap,
        aq,
        &mut lo[lay.off_g..],
        hi,
        ia,
        ib,
        nn,
    );
}

/// `call rhs(x, y, zk, ap, aq, f(1,inf), fd(1,1,infd), h, d, ia, i)`.
#[allow(clippy::too_many_arguments)]
fn call_rhs(
    lay: &Layout,
    w: &mut [f64],
    xv: f64,
    y: &[f64],
    zk: &[f64],
    ap: &[f64],
    aq: &[f64],
    rhs: &mut NrkRhs<'_>,
    inf: usize,
    infd: usize,
    ia: usize,
    i: usize,
    _later: bool,
) {
    let (head, rest) = w.split_at_mut(lay.off_h);
    let f = &mut head[lay.f(1, inf)..];
    let (h, rest) = rest.split_at_mut(lay.off_fd - lay.off_h);
    let (fd, rest) = rest.split_at_mut(lay.off_hd - lay.off_fd);
    let fd = &mut fd[lay.fd(1, 1, infd) - lay.off_fd..];
    let d = &mut rest[lay.off_d - lay.off_hd..];
    rhs(xv, y, zk, ap, aq, f, fd, h, d, ia, i);
}
