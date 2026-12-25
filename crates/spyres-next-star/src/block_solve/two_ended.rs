// SPDX-License-Identifier: GPL-3.0-or-later
//! The LU kernel: each segment eliminated from both ends toward a meeting
//! zone, with quiet zones kept as multiples of the identity (`#2228`).
//!
//! **Two ends.** A segment `a..=b` (zones joined by mixed faces) is split
//! at a meeting zone `p`. The top half `a..=p` is eliminated downward as
//! in the one-ended form,
//!   `X_k = B_k + lo_k (X_{k-1} + up_{k-1} I)^{-1} X_{k-1}`,
//!   `r'_k = r_k + lo_k (X_{k-1} + up_{k-1} I)^{-1} r'_{k-1}`,
//! and the bottom half `p+1..=b` upward with the roles of `lo` and `up`
//! exchanged,
//!   `X_k = B_k + up_k (X_{k+1} + lo_{k+1} I)^{-1} X_{k+1}`.
//! At `p` both meet:
//!   `C_p = X_p + up_p (X_{p+1} + lo_{p+1} I)^{-1} X_{p+1}`,
//!   `C_p d_p = r'_p + up_p (X_{p+1} + lo_{p+1} I)^{-1} r''_{p+1}`,
//! where `X_p` and `r'_p` come from the top half. Neither form subtracts
//! mixing terms from each other, so the reaction part survives large `lo`
//! and `up`. The back substitution runs outward from `p`:
//! `d_k = d_{k+1} + (X_k + up_k I)^{-1} (r'_k - X_k d_{k+1})` above it and
//! `d_k = d_{k-1} + (X_k + lo_k I)^{-1} (r''_k - X_k d_{k-1})` below.
//!
//! The halves are independent until `p`, so a long chain becomes two
//! tasks of about the same length: the critical path on several threads
//! is about half the chain. `p` splits the burning zones of the segment
//! in two (the middle zone when none is quiet). It depends on the data
//! only, so the bits do not depend on the thread count.
//!
//! **Quiet zones.** With a threshold `delta`, a zone whose reaction block
//! satisfies `rho_k = max_i sum_j |B_k - I|_ij <= delta` (the row sums of
//! `dt J_k`) has `B_k` replaced by `I`. The solve is then that of a
//! matrix `M` close to the true one, `A - M = -dt J` on quiet zones only,
//! and the Newton iteration that uses it contracts at a rate set by
//! `rho` (the residual stays exact; `#2228` design notes). While every
//! zone before it in its half is quiet too, `X_k` stays a multiple of `I`
//! and costs `O(N)`. Quiet zones lie at the ends of segments, the burning
//! ones in between, so both halves start with a scalar run. A zone above
//! `delta`, or with a non-finite entry, always takes the dense path.
//!
//! **Order of failures.** All forward eliminations are checked before any
//! meeting or back substitution, and in both phases the first failing
//! pack in zone order is reported, with the zone that failed; within a
//! half that is the first zone in its own elimination order.

use std::sync::Arc;

use spyres_next_micro::pool::{map_chunks, Pool};

use super::{
    coupled, lu_factor, lu_solve, BlockFailure, BlockSystem, Dim, PACK_ZONES,
};

/// One half of a segment.
#[derive(Debug, Clone, Copy)]
struct Half {
    /// Lowest and highest zone (inclusive).
    lo: usize,
    hi: usize,
    /// The top half (eliminated downward, holds the meeting zone `hi`).
    top: bool,
    /// Index of the segment's other half in the half list, if any.
    other: Option<usize>,
    /// The pack that holds this half.
    pack: usize,
}

/// Forward results of one pack (whole halves, contiguous zones), by zone
/// `k` at `q = k - lo`.
struct PackOut {
    lo: usize,
    /// `X_k` is `xs[q] I` (scalar) rather than `x[q]` (dense).
    scalar: Vec<bool>,
    xs: Vec<f64>,
    /// `1 / (x_k + out_k)` for scalar zones.
    sinv: Vec<f64>,
    x: Vec<f64>,
    /// LU of `X_k + out_k I` (not formed at the meeting zone).
    f: Vec<f64>,
    piv: Vec<usize>,
    r: Vec<f64>,
}

impl PackOut {
    fn new(n: usize, lo: usize, len: usize) -> Self {
        let nn = n * n;
        PackOut {
            lo,
            scalar: vec![false; len],
            xs: vec![0.0; len],
            sinv: vec![0.0; len],
            x: vec![0.0; len * nn],
            f: vec![0.0; len * nn],
            piv: vec![0; len * n],
            r: vec![0.0; len * n],
        }
    }
}

/// Work arrays of one task.
struct Scratch {
    acc: Vec<f64>,
    cm: Vec<f64>,
    racc: Vec<f64>,
    e: Vec<f64>,
    t: Vec<f64>,
    piv: Vec<usize>,
}

impl Scratch {
    fn new(n: usize) -> Self {
        Scratch {
            acc: vec![0.0; n * n],
            cm: vec![0.0; n * n],
            racc: vec![0.0; n],
            e: vec![0.0; n],
            t: vec![0.0; n],
            piv: vec![0; n],
        }
    }
}

/// The coupling into zone `k` from the zone eliminated before it, and the
/// coupling out of `k` toward the next one.
#[inline]
fn couplings(sys: &BlockSystem, top: bool, k: usize) -> (f64, f64) {
    if top {
        (sys.lo[k], sys.up[k])
    } else {
        (sys.up[k], sys.lo[k])
    }
}

/// The contribution of a finished zone `kp` with coupling `c`: writes
/// `c (X_kp + out I)^{-1} r'_kp` into `w.racc`, and either returns the
/// scalar `c x/(x + out)` (scalar `kp`) or writes the dense
/// `c (X_kp + out I)^{-1} X_kp` into `w.acc` and returns `None`.
#[inline]
fn contribution<D: Dim>(
    d: D,
    o: &PackOut,
    kp: usize,
    c: f64,
    w: &mut Scratch,
) -> Option<f64> {
    let n = d.n();
    let nn = n * n;
    let q = kp - o.lo;
    let rp = &o.r[q * n..(q + 1) * n];
    if o.scalar[q] {
        let g = o.sinv[q];
        for i in 0..n {
            w.racc[i] = c * (g * rp[i]);
        }
        return Some(c * (o.xs[q] * g));
    }
    let (fp, pp) = (&o.f[q * nn..(q + 1) * nn], &o.piv[q * n..(q + 1) * n]);
    let xp = &o.x[q * nn..(q + 1) * nn];
    for j in 0..n {
        w.e.copy_from_slice(&xp[j * n..(j + 1) * n]);
        lu_solve(d, fp, pp, &mut w.e);
        for i in 0..n {
            w.acc[j * n + i] = c * w.e[i];
        }
    }
    w.e.copy_from_slice(rp);
    lu_solve(d, fp, pp, &mut w.e);
    for i in 0..n {
        w.racc[i] = c * w.e[i];
    }
    None
}

/// Forward elimination of one half into its pack's storage.
fn eliminate<D: Dim>(
    d: D,
    sys: &BlockSystem,
    quiet: &[bool],
    h: Half,
    o: &mut PackOut,
    w: &mut Scratch,
) -> Result<(), BlockFailure> {
    let n = d.n();
    let nn = n * n;
    let len = h.hi + 1 - h.lo;
    for step in 0..len {
        let k = if h.top { h.lo + step } else { h.hi - step };
        let q = k - o.lo;
        let (c_in, c_out) = couplings(sys, h.top, k);
        // Contribution of the zone before (none, scalar or dense).
        let (from_scalar, from_dense) = if step == 0 {
            w.racc.fill(0.0);
            (0.0, false)
        } else {
            let kp = if h.top { k - 1 } else { k + 1 };
            match contribution(d, o, kp, c_in, w) {
                Some(s) => (s, false),
                None => (0.0, true),
            }
        };
        {
            let rk = &mut o.r[q * n..(q + 1) * n];
            for i in 0..n {
                rk[i] = sys.r[k * n + i] + w.racc[i];
            }
        }
        let scalar = quiet[k] && !from_dense;
        o.scalar[q] = scalar;
        if scalar {
            o.xs[q] = 1.0 + from_scalar;
        } else {
            let xk = &mut o.x[q * nn..(q + 1) * nn];
            if quiet[k] {
                xk.fill(0.0);
                for i in 0..n {
                    xk[i * n + i] = 1.0;
                }
            } else {
                xk.copy_from_slice(&sys.b[k * nn..(k + 1) * nn]);
            }
            if from_dense {
                for (v, a) in xk.iter_mut().zip(&w.acc) {
                    *v += a;
                }
            } else {
                for i in 0..n {
                    xk[i * n + i] += from_scalar;
                }
            }
        }
        let meet = h.top && k == h.hi;
        if !meet {
            if scalar {
                let den = o.xs[q] + c_out;
                if den == 0.0 || !den.is_finite() {
                    return Err(BlockFailure::Singular(k));
                }
                o.sinv[q] = 1.0 / den;
            } else {
                let (x, f) = (
                    &o.x[q * nn..(q + 1) * nn],
                    &mut o.f[q * nn..(q + 1) * nn],
                );
                f.copy_from_slice(x);
                for i in 0..n {
                    f[i * n + i] += c_out;
                }
                lu_factor(d, f, &mut w.piv)
                    .map_err(|()| BlockFailure::Singular(k))?;
                o.piv[q * n..(q + 1) * n].copy_from_slice(&w.piv);
            }
        }
        let bad = if scalar {
            !(o.xs[q].is_finite() && o.sinv[q].is_finite())
        } else {
            o.x[q * nn..(q + 1) * nn]
                .iter()
                .chain(&o.f[q * nn..(q + 1) * nn])
                .any(|v| !v.is_finite())
        };
        if bad || o.r[q * n..(q + 1) * n].iter().any(|v| !v.is_finite()) {
            return Err(BlockFailure::NonFinite(k));
        }
    }
    Ok(())
}

/// `d_p` at the meeting zone of the segment whose top half is `top`,
/// written into `dp`.
fn meet<D: Dim>(
    d: D,
    sys: &BlockSystem,
    outs: &[PackOut],
    halves: &[Half],
    top: usize,
    dp: &mut [f64],
    w: &mut Scratch,
) -> Result<(), BlockFailure> {
    let n = d.n();
    let nn = n * n;
    let h = halves[top];
    let o = &outs[h.pack];
    let p = h.hi;
    let q = p - o.lo;
    // below: None (no lower half), Some(Some(s)) scalar, Some(None) dense.
    let below = h.other.map(|bi| {
        let ob = &outs[halves[bi].pack];
        contribution(d, ob, p + 1, sys.up[p], w)
    });
    for i in 0..n {
        dp[i] = o.r[q * n + i] + if below.is_some() { w.racc[i] } else { 0.0 };
    }
    if o.scalar[q] && !matches!(below, Some(None)) {
        let c = o.xs[q] + below.flatten().unwrap_or(0.0);
        if c == 0.0 || !c.is_finite() {
            return Err(BlockFailure::Singular(p));
        }
        for v in dp.iter_mut() {
            *v /= c;
        }
    } else {
        if o.scalar[q] {
            w.cm.fill(0.0);
            for i in 0..n {
                w.cm[i * n + i] = o.xs[q];
            }
        } else {
            w.cm.copy_from_slice(&o.x[q * nn..(q + 1) * nn]);
        }
        match below {
            Some(None) => {
                for (v, a) in w.cm.iter_mut().zip(&w.acc) {
                    *v += a;
                }
            }
            Some(Some(s)) => {
                for i in 0..n {
                    w.cm[i * n + i] += s;
                }
            }
            None => {}
        }
        lu_factor(d, &mut w.cm, &mut w.piv)
            .map_err(|()| BlockFailure::Singular(p))?;
        lu_solve(d, &w.cm, &w.piv, dp);
    }
    if dp.iter().any(|v| !v.is_finite()) {
        return Err(BlockFailure::NonFinite(p));
    }
    Ok(())
}

/// Back substitution of one half outward from its meeting zone, writing
/// zones `h.lo..=h.hi` of `x` (zone `x0` at offset 0); `dp` is `d_p`.
fn back<D: Dim>(
    d: D,
    o: &PackOut,
    h: Half,
    dp: &[f64],
    x: &mut [f64],
    x0: usize,
    w: &mut Scratch,
) -> Result<(), BlockFailure> {
    let n = d.n();
    let nn = n * n;
    // `next` is the solution of the zone toward the meeting zone.
    let (count, mut prev) = if h.top {
        let p = h.hi;
        x[(p - x0) * n..(p - x0 + 1) * n].copy_from_slice(dp);
        (h.hi - h.lo, p)
    } else {
        (h.hi + 1 - h.lo, usize::MAX)
    };
    for step in 0..count {
        let k = if h.top { h.hi - 1 - step } else { h.lo + step };
        let q = k - o.lo;
        let next: &[f64] = if prev == usize::MAX {
            dp
        } else {
            &x[(prev - x0) * n..(prev - x0 + 1) * n]
        };
        let rq = &o.r[q * n..(q + 1) * n];
        if o.scalar[q] {
            let (xs, g) = (o.xs[q], o.sinv[q]);
            for i in 0..n {
                w.e[i] = next[i] + (rq[i] - xs * next[i]) * g;
            }
        } else {
            let xq = &o.x[q * nn..(q + 1) * nn];
            w.t.copy_from_slice(rq);
            for j in 0..n {
                for i in 0..n {
                    w.t[i] -= xq[j * n + i] * next[j];
                }
            }
            lu_solve(
                d,
                &o.f[q * nn..(q + 1) * nn],
                &o.piv[q * n..(q + 1) * n],
                &mut w.t,
            );
            for i in 0..n {
                w.e[i] = next[i] + w.t[i];
            }
        }
        if w.e.iter().any(|v| !v.is_finite()) {
            return Err(BlockFailure::NonFinite(k));
        }
        x[(k - x0) * n..(k - x0 + 1) * n].copy_from_slice(&w.e);
        prev = k;
    }
    Ok(())
}

/// Splits every segment at its meeting zone and packs the halves (whole
/// halves, in zone order, at least [`PACK_ZONES`] zones per pack).
fn plan(
    sys: &BlockSystem,
    quiet: &[bool],
    split: bool,
) -> (Vec<Half>, Vec<std::ops::Range<usize>>) {
    let nz = sys.n_zones();
    let mut halves: Vec<Half> = Vec::new();
    let mut start = 0;
    for k in 1..=nz {
        if k < nz && coupled(&sys.lo, &sys.up, k) {
            continue;
        }
        let (a, b) = (start, k - 1);
        start = k;
        let first = (a..=b).find(|&z| !quiet[z]);
        let last = (a..=b).rev().find(|&z| !quiet[z]);
        let p = match (first, last) {
            (Some(f), Some(l)) if split => f + (l - f) / 2,
            _ => b,
        };
        let ti = halves.len();
        halves.push(Half {
            lo: a,
            hi: p,
            top: true,
            other: None,
            pack: 0,
        });
        if p < b {
            halves[ti].other = Some(ti + 1);
            halves.push(Half {
                lo: p + 1,
                hi: b,
                top: false,
                other: Some(ti),
                pack: 0,
            });
        }
    }
    let mut packs = Vec::new();
    let (mut s, mut zones) = (0, 0);
    for (i, h) in halves.iter_mut().enumerate() {
        h.pack = packs.len();
        zones += h.hi + 1 - h.lo;
        if zones >= PACK_ZONES {
            packs.push(s..i + 1);
            s = i + 1;
            zones = 0;
        }
    }
    if s < halves.len() {
        packs.push(s..halves.len());
    }
    (halves, packs)
}

/// Zones whose reaction block is within `delta` of the identity in the
/// row-sum norm (all `false` without a threshold).
pub(super) fn quiet_zones<D: Dim>(
    d: D,
    sys: &BlockSystem,
    delta: Option<f64>,
) -> Vec<bool> {
    let n = d.n();
    let nn = n * n;
    let nz = sys.n_zones();
    let Some(delta) = delta else {
        return vec![false; nz];
    };
    (0..nz)
        .map(|k| {
            let b = &sys.b[k * nn..(k + 1) * nn];
            let mut rho: f64 = 0.0;
            for i in 0..n {
                let mut s = 0.0;
                for j in 0..n {
                    let v = b[j * n + i] - if i == j { 1.0 } else { 0.0 };
                    s += v.abs();
                }
                rho = if s > rho || s.is_nan() { s } else { rho };
            }
            rho <= delta
        })
        .collect()
}

/// The two-ended LU solve; returns the solution and the number of quiet
/// zones.
pub(super) fn solve<D: Dim>(
    d: D,
    sys: &Arc<BlockSystem>,
    delta: Option<f64>,
    split: bool,
    pool: Option<&Pool>,
) -> Result<(Vec<f64>, usize), BlockFailure> {
    let n = d.n();
    let quiet = quiet_zones(d, sys, delta);
    let n_quiet = quiet.iter().filter(|q| **q).count();
    let (halves, packs) = plan(sys, &quiet, split);
    let (halves, packs, quiet) =
        (Arc::new(halves), Arc::new(packs), Arc::new(quiet));
    // Phase 1: forward elimination of every half, pack by pack.
    let fwd = {
        let (s2, h2, p2, q2) = (
            Arc::clone(sys),
            Arc::clone(&halves),
            Arc::clone(&packs),
            Arc::clone(&quiet),
        );
        move |c: usize| -> Result<PackOut, BlockFailure> {
            let range = p2[c].clone();
            let lo = h2[range.start].lo;
            let mut o = PackOut::new(n, lo, h2[range.end - 1].hi + 1 - lo);
            let mut w = Scratch::new(n);
            for i in range {
                eliminate(d, &s2, &q2, h2[i], &mut o, &mut w)?;
            }
            Ok(o)
        }
    };
    let res: Vec<Result<PackOut, BlockFailure>> = match pool {
        Some(pool) if packs.len() > 1 => map_chunks(pool, packs.len(), fwd),
        _ => (0..packs.len()).map(fwd).collect(),
    };
    let mut outs = Vec::with_capacity(packs.len());
    for r in res {
        outs.push(r?);
    }
    let outs = Arc::new(outs);
    // Phase 2: meeting zones and back substitution, pack by pack.
    let bwd = {
        let (s2, h2, p2, o2) = (
            Arc::clone(sys),
            Arc::clone(&halves),
            Arc::clone(&packs),
            Arc::clone(&outs),
        );
        move |c: usize| -> Result<Vec<f64>, BlockFailure> {
            let range = p2[c].clone();
            let x0 = h2[range.start].lo;
            let mut x = vec![0.0; (h2[range.end - 1].hi + 1 - x0) * n];
            let mut w = Scratch::new(n);
            let mut dp = vec![0.0; n];
            let mut have: Option<usize> = None;
            for i in range {
                let h = h2[i];
                let top = if h.top { i } else { h.other.unwrap_or(i) };
                if have != Some(top) {
                    meet(d, &s2, &o2, &h2, top, &mut dp, &mut w)?;
                    have = Some(top);
                }
                back(d, &o2[h.pack], h, &dp, &mut x, x0, &mut w)?;
            }
            Ok(x)
        }
    };
    let res: Vec<Result<Vec<f64>, BlockFailure>> = match pool {
        Some(pool) if packs.len() > 1 => map_chunks(pool, packs.len(), bwd),
        _ => (0..packs.len()).map(bwd).collect(),
    };
    let mut x = Vec::with_capacity(sys.n_zones() * n);
    for r in res {
        x.extend(r?);
    }
    Ok((x, n_quiet))
}
