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
//! **Decay block.** Rates that do not depend on temperature or density
//! (the beta decays ni56 -> co56 -> fe56 of the 22-species networks) keep
//! `B_k - I` from being small in every zone. The caller may give the
//! species `A` of such a block and its exact entries `C` (the `A x A` part
//! of `B_k` it expects, the same in every zone). A zone is then quiet when
//! its `A x A` part equals `C` bit for bit, checked zone by zone, and the
//! rest of `B_k - I` is within `delta` in both the row and the column sums
//! (the column form holds for a mass-conserving decay block; `#2228`
//! design notes). Its block becomes `I` outside `A` and `C` on `A x A`,
//! exactly; a zone whose decay part differs takes the dense path, unless
//! all of `B_k - I` is within `delta`, which makes it quiet as `I`. The
//! eliminated block keeps that form: a scalar outside `A` and a small
//! dense block on `A`, `O(N + |A|^3)` per zone.
//!
//! **Order of failures.** All forward eliminations are checked before any
//! meeting or back substitution, and in both phases the first failing
//! pack in zone order is reported, with the zone that failed; within a
//! half that is the first zone in its own elimination order.

use std::sync::Arc;

use spyres_next_micro::pool::{map_chunks, Pool};

use super::{
    coupled, lu_factor, lu_solve, BlockFailure, BlockSystem, DecayBlock, Dim,
    Dyn, PACK_ZONES,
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

/// The decay species of a solve (empty without a decay block).
#[derive(Debug, Clone, Default)]
struct Dec {
    /// Species of the block, in order.
    idx: Vec<usize>,
    /// Whether each species is in the block.
    in_a: Vec<bool>,
    /// The exact block `C` (`a x a`, column-major).
    c: Vec<f64>,
    /// The `a x a` identity (the decay part of a zone quiet without it).
    eye: Vec<f64>,
}

/// How a zone's reaction block enters the solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Quiet {
    /// In full.
    Dense,
    /// As `I` (all of `B_k - I` within `delta`).
    Identity,
    /// As `I` with the decay block `C` (decay part equal to `C`, the rest
    /// within `delta`).
    Decay,
}

impl Dec {
    fn new(n: usize, d: Option<&DecayBlock>) -> Self {
        let Some(d) = d else {
            return Dec {
                idx: Vec::new(),
                in_a: vec![false; n],
                c: Vec::new(),
                eye: Vec::new(),
            };
        };
        let mut in_a = vec![false; n];
        for &i in &d.species {
            in_a[i] = true;
        }
        let a = d.species.len();
        let mut eye = vec![0.0; a * a];
        for u in 0..a {
            eye[u * a + u] = 1.0;
        }
        Dec {
            idx: d.species.clone(),
            in_a,
            c: d.block.clone(),
            eye,
        }
    }

    fn a(&self) -> usize {
        self.idx.len()
    }
}

/// Forward results of one pack (whole halves, contiguous zones), by zone
/// `k` at `q = k - lo`. A structured zone has `X_k = xs I` outside the
/// decay species and the small block `g` on them; a dense zone has `x`.
struct PackOut {
    lo: usize,
    structured: Vec<bool>,
    xs: Vec<f64>,
    /// `1 / (xs + out_k)` for structured zones.
    sinv: Vec<f64>,
    /// Small block on the decay species, and the LU of `g + out_k I`.
    g: Vec<f64>,
    gf: Vec<f64>,
    gpiv: Vec<usize>,
    x: Vec<f64>,
    /// LU of `X_k + out_k I` (not formed at the meeting zone).
    f: Vec<f64>,
    piv: Vec<usize>,
    r: Vec<f64>,
}

/// [`PackOut`] buffers kept between solves (`#2225`): zeroing fresh
/// `len n^2` arrays on every solve cost about a tenth of the 22-species
/// solve. A reused buffer is resized, not cleared: [`eliminate`] writes
/// every entry a later phase reads, and at a meeting zone it writes the
/// zeros a fresh buffer held in the factors it does not form. Bounded by
/// [`POOL_MAX`] buffers; the memory is that of the largest solves seen.
static POOL: std::sync::Mutex<Vec<PackOut>> = std::sync::Mutex::new(Vec::new());

/// Buffers [`POOL`] keeps at most.
const POOL_MAX: usize = 64;

fn pool_lock() -> std::sync::MutexGuard<'static, Vec<PackOut>> {
    POOL.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Sets every buffer in [`POOL`] to NaN (tests: a reused buffer must not
/// leak into a result).
#[cfg(test)]
pub(super) fn poison_pool() {
    for o in pool_lock().iter_mut() {
        for v in [
            &mut o.xs,
            &mut o.sinv,
            &mut o.g,
            &mut o.gf,
            &mut o.x,
            &mut o.f,
            &mut o.r,
        ] {
            v.fill(f64::NAN);
        }
        o.structured.fill(true);
        o.gpiv.fill(usize::MAX);
        o.piv.fill(usize::MAX);
    }
}

/// While set, every solve allocates fresh buffers (tests: the reference).
#[cfg(test)]
pub(super) static FRESH: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Buffers returned to [`POOL`] so far (tests: a solve did return some; the
/// pool's own length also depends on tests running at the same time).
#[cfg(test)]
pub(super) static RETURNED: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

impl PackOut {
    /// A buffer for `len` zones from `lo`: one from [`POOL`] (best fit),
    /// resized, or a new one.
    fn take(n: usize, a: usize, lo: usize, len: usize) -> Self {
        #[cfg(test)]
        if FRESH.load(std::sync::atomic::Ordering::SeqCst) {
            return Self::new(n, a, lo, len);
        }
        let need = len * n * n;
        let mut p = pool_lock();
        // The smallest buffer that holds `need` without growing, else the
        // largest (it grows least).
        let fit = (0..p.len())
            .filter(|&i| p[i].x.capacity() >= need)
            .min_by_key(|&i| p[i].x.capacity())
            .or_else(|| (0..p.len()).max_by_key(|&i| p[i].x.capacity()));
        let Some(mut o) = fit.map(|i| p.swap_remove(i)) else {
            drop(p);
            return Self::new(n, a, lo, len);
        };
        drop(p);
        let nn = n * n;
        o.lo = lo;
        o.structured.resize(len, false);
        o.xs.resize(len, 0.0);
        o.sinv.resize(len, 0.0);
        o.g.resize(len * a * a, 0.0);
        o.gf.resize(len * a * a, 0.0);
        o.gpiv.resize(len * a, 0);
        o.x.resize(len * nn, 0.0);
        o.f.resize(len * nn, 0.0);
        o.piv.resize(len * n, 0);
        o.r.resize(len * n, 0.0);
        o
    }

    /// Returns buffers to [`POOL`], up to [`POOL_MAX`].
    fn give_back(outs: Vec<PackOut>) {
        let mut p = pool_lock();
        for o in outs {
            if p.len() >= POOL_MAX {
                break;
            }
            p.push(o);
            #[cfg(test)]
            RETURNED.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }

    fn new(n: usize, a: usize, lo: usize, len: usize) -> Self {
        let nn = n * n;
        PackOut {
            lo,
            structured: vec![false; len],
            xs: vec![0.0; len],
            sinv: vec![0.0; len],
            g: vec![0.0; len * a * a],
            gf: vec![0.0; len * a * a],
            gpiv: vec![0; len * a],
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
    /// Small-block contribution and work vector.
    sacc: Vec<f64>,
    se: Vec<f64>,
    sm: Vec<f64>,
    spiv: Vec<usize>,
}

impl Scratch {
    fn new(n: usize, a: usize) -> Self {
        Scratch {
            acc: vec![0.0; n * n],
            cm: vec![0.0; n * n],
            racc: vec![0.0; n],
            e: vec![0.0; n],
            t: vec![0.0; n],
            piv: vec![0; n],
            sacc: vec![0.0; a * a],
            se: vec![0.0; a],
            sm: vec![0.0; a * a],
            spiv: vec![0; a],
        }
    }
}

/// What the zone eliminated before contributes.
#[derive(Debug, Clone, Copy, PartialEq)]
enum From {
    /// Nothing (first zone of a half).
    Nothing,
    /// A scalar outside the decay species and `w.sacc` on them.
    Structured(f64),
    /// The dense `w.acc`.
    Dense,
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
/// `c (X_kp + out I)^{-1} r'_kp` into `w.racc`, and `c (X_kp + out I)^{-1}
/// X_kp` into `w.sacc` and the returned scalar (structured `kp`) or into
/// `w.acc` (dense `kp`).
#[inline]
fn contribution<D: Dim>(
    d: D,
    dec: &Dec,
    o: &PackOut,
    kp: usize,
    c: f64,
    w: &mut Scratch,
) -> From {
    let n = d.n();
    let nn = n * n;
    let q = kp - o.lo;
    let rp = &o.r[q * n..(q + 1) * n];
    if o.structured[q] {
        let g = o.sinv[q];
        for i in 0..n {
            w.racc[i] = c * (g * rp[i]);
        }
        let a = dec.a();
        if a > 0 {
            let sd = Dyn(a);
            let (gf, gp) = (
                &o.gf[q * a * a..(q + 1) * a * a],
                &o.gpiv[q * a..(q + 1) * a],
            );
            let gq = &o.g[q * a * a..(q + 1) * a * a];
            for (u, &i) in dec.idx.iter().enumerate() {
                w.se[u] = rp[i];
            }
            lu_solve(sd, gf, gp, &mut w.se);
            for (u, &i) in dec.idx.iter().enumerate() {
                w.racc[i] = c * w.se[u];
            }
            for v in 0..a {
                w.se.copy_from_slice(&gq[v * a..(v + 1) * a]);
                lu_solve(sd, gf, gp, &mut w.se);
                for u in 0..a {
                    w.sacc[v * a + u] = c * w.se[u];
                }
            }
        }
        return From::Structured(c * (o.xs[q] * g));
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
    From::Dense
}

/// Writes the dense form of the quiet block `M_k` (`I`, with `small` on
/// the decay species) into `x`.
fn quiet_block(n: usize, dec: &Dec, small: &[f64], x: &mut [f64]) {
    x.fill(0.0);
    for i in 0..n {
        x[i * n + i] = 1.0;
    }
    let a = dec.a();
    for (v, &j) in dec.idx.iter().enumerate() {
        for (u, &i) in dec.idx.iter().enumerate() {
            x[j * n + i] = small[v * a + u];
        }
    }
}

/// Adds a structured contribution (scalar `s` outside the decay species,
/// `sacc` on them) to a dense block.
fn add_structured(n: usize, dec: &Dec, s: f64, sacc: &[f64], x: &mut [f64]) {
    let a = dec.a();
    for i in 0..n {
        if !dec.in_a[i] {
            x[i * n + i] += s;
        }
    }
    for (v, &j) in dec.idx.iter().enumerate() {
        for (u, &i) in dec.idx.iter().enumerate() {
            x[j * n + i] += sacc[v * a + u];
        }
    }
}

/// Forward elimination of one half into its pack's storage.
#[allow(clippy::too_many_lines)]
fn eliminate<D: Dim>(
    d: D,
    sys: &BlockSystem,
    quiet: &[Quiet],
    dec: &Dec,
    h: Half,
    o: &mut PackOut,
    w: &mut Scratch,
) -> Result<(), BlockFailure> {
    let n = d.n();
    let nn = n * n;
    let a = dec.a();
    let len = h.hi + 1 - h.lo;
    for step in 0..len {
        let k = if h.top { h.lo + step } else { h.hi - step };
        let q = k - o.lo;
        let (c_in, c_out) = couplings(sys, h.top, k);
        let from = if step == 0 {
            w.racc.fill(0.0);
            From::Nothing
        } else {
            let kp = if h.top { k - 1 } else { k + 1 };
            contribution(d, dec, o, kp, c_in, w)
        };
        {
            let rk = &mut o.r[q * n..(q + 1) * n];
            for i in 0..n {
                rk[i] = sys.r[k * n + i] + w.racc[i];
            }
        }
        let small = match quiet[k] {
            Quiet::Decay => &dec.c[..],
            _ => &dec.eye[..],
        };
        let structured = quiet[k] != Quiet::Dense && from != From::Dense;
        o.structured[q] = structured;
        if structured {
            let gk = &mut o.g[q * a * a..(q + 1) * a * a];
            gk.copy_from_slice(small);
            o.xs[q] = 1.0;
            if let From::Structured(s) = from {
                o.xs[q] += s;
                for (v, sv) in gk.iter_mut().zip(&w.sacc) {
                    *v += sv;
                }
            }
        } else {
            let xk = &mut o.x[q * nn..(q + 1) * nn];
            if quiet[k] == Quiet::Dense {
                xk.copy_from_slice(&sys.b[k * nn..(k + 1) * nn]);
            } else {
                quiet_block(n, dec, small, xk);
            }
            match from {
                From::Dense => {
                    for (v, ac) in xk.iter_mut().zip(&w.acc) {
                        *v += ac;
                    }
                }
                From::Structured(s) => add_structured(n, dec, s, &w.sacc, xk),
                From::Nothing => {}
            }
        }
        let meet = h.top && k == h.hi;
        if meet {
            // Not formed at the meeting zone; a fresh buffer held zeros
            // here, and the finiteness check below reads them.
            o.f[q * nn..(q + 1) * nn].fill(0.0);
            o.piv[q * n..(q + 1) * n].fill(0);
            o.sinv[q] = 0.0;
            o.gf[q * a * a..(q + 1) * a * a].fill(0.0);
            o.gpiv[q * a..(q + 1) * a].fill(0);
        } else {
            if structured {
                let den = o.xs[q] + c_out;
                if den == 0.0 || !den.is_finite() {
                    return Err(BlockFailure::Singular(k));
                }
                o.sinv[q] = 1.0 / den;
                if a > 0 {
                    let gf = &mut o.gf[q * a * a..(q + 1) * a * a];
                    gf.copy_from_slice(&o.g[q * a * a..(q + 1) * a * a]);
                    for u in 0..a {
                        gf[u * a + u] += c_out;
                    }
                    lu_factor(Dyn(a), gf, &mut w.spiv)
                        .map_err(|()| BlockFailure::Singular(k))?;
                    o.gpiv[q * a..(q + 1) * a].copy_from_slice(&w.spiv);
                }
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
        let bad = if structured {
            !(o.xs[q].is_finite() && o.sinv[q].is_finite())
                || o.g[q * a * a..(q + 1) * a * a]
                    .iter()
                    .chain(&o.gf[q * a * a..(q + 1) * a * a])
                    .any(|v| !v.is_finite())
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
#[allow(clippy::too_many_arguments)]
fn meet<D: Dim>(
    d: D,
    sys: &BlockSystem,
    dec: &Dec,
    outs: &[PackOut],
    halves: &[Half],
    top: usize,
    dp: &mut [f64],
    w: &mut Scratch,
) -> Result<(), BlockFailure> {
    let n = d.n();
    let nn = n * n;
    let a = dec.a();
    let h = halves[top];
    let o = &outs[h.pack];
    let p = h.hi;
    let q = p - o.lo;
    let below = match h.other {
        Some(bi) => {
            contribution(d, dec, &outs[halves[bi].pack], p + 1, sys.up[p], w)
        }
        None => From::Nothing,
    };
    for i in 0..n {
        dp[i] = o.r[q * n + i]
            + if below == From::Nothing {
                0.0
            } else {
                w.racc[i]
            };
    }
    if o.structured[q] && below != From::Dense {
        let s_b = if let From::Structured(s) = below {
            s
        } else {
            0.0
        };
        let c = o.xs[q] + s_b;
        if c == 0.0 || !c.is_finite() {
            return Err(BlockFailure::Singular(p));
        }
        for i in 0..n {
            if !dec.in_a[i] {
                dp[i] /= c;
            }
        }
        if a > 0 {
            w.sm.copy_from_slice(&o.g[q * a * a..(q + 1) * a * a]);
            if matches!(below, From::Structured(_)) {
                for (v, sv) in w.sm.iter_mut().zip(&w.sacc) {
                    *v += sv;
                }
            }
            lu_factor(Dyn(a), &mut w.sm, &mut w.spiv)
                .map_err(|()| BlockFailure::Singular(p))?;
            for (u, &i) in dec.idx.iter().enumerate() {
                w.se[u] = dp[i];
            }
            lu_solve(Dyn(a), &w.sm, &w.spiv, &mut w.se);
            for (u, &i) in dec.idx.iter().enumerate() {
                dp[i] = w.se[u];
            }
        }
    } else {
        if o.structured[q] {
            w.cm.fill(0.0);
            let (xs, g) = (o.xs[q], o.g[q * a * a..(q + 1) * a * a].to_vec());
            add_structured(n, dec, xs, &g, &mut w.cm);
        } else {
            w.cm.copy_from_slice(&o.x[q * nn..(q + 1) * nn]);
        }
        match below {
            From::Dense => {
                for (v, ac) in w.cm.iter_mut().zip(&w.acc) {
                    *v += ac;
                }
            }
            From::Structured(s) => {
                let sacc = w.sacc.clone();
                add_structured(n, dec, s, &sacc, &mut w.cm);
            }
            From::Nothing => {}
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
#[allow(clippy::too_many_arguments)]
fn back<D: Dim>(
    d: D,
    dec: &Dec,
    o: &PackOut,
    h: Half,
    dp: &[f64],
    x: &mut [f64],
    x0: usize,
    w: &mut Scratch,
) -> Result<(), BlockFailure> {
    let n = d.n();
    let nn = n * n;
    let a = dec.a();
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
        if o.structured[q] {
            let (xs, g) = (o.xs[q], o.sinv[q]);
            for i in 0..n {
                w.e[i] = next[i] + (rq[i] - xs * next[i]) * g;
            }
            if a > 0 {
                let gq = &o.g[q * a * a..(q + 1) * a * a];
                for (u, &i) in dec.idx.iter().enumerate() {
                    w.se[u] = rq[i];
                }
                for (v, &j) in dec.idx.iter().enumerate() {
                    for u in 0..a {
                        w.se[u] -= gq[v * a + u] * next[j];
                    }
                }
                lu_solve(
                    Dyn(a),
                    &o.gf[q * a * a..(q + 1) * a * a],
                    &o.gpiv[q * a..(q + 1) * a],
                    &mut w.se,
                );
                for (u, &i) in dec.idx.iter().enumerate() {
                    w.e[i] = next[i] + w.se[u];
                }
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
    quiet: &[Quiet],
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
        let first = (a..=b).find(|&z| quiet[z] == Quiet::Dense);
        let last = (a..=b).rev().find(|&z| quiet[z] == Quiet::Dense);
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

/// How each zone enters the solve under `delta` (all [`Quiet::Dense`]
/// without a threshold): [`Quiet::Identity`] when the row sums of
/// `|B_k - I|` are within `delta`; otherwise, with a decay block,
/// [`Quiet::Decay`] when the `A x A` part equals `C` bit for bit and the
/// rest of `|B_k - I|` is within `delta` in the row and the column sums.
pub(super) fn quiet_zones<D: Dim>(
    d: D,
    sys: &Arc<BlockSystem>,
    delta: Option<f64>,
    decay: Option<&DecayBlock>,
    pool: Option<&Pool>,
) -> Vec<Quiet> {
    let n = d.n();
    let nz = sys.n_zones();
    let Some(delta) = delta else {
        return vec![Quiet::Dense; nz];
    };
    let dec = Arc::new(Dec::new(n, decay));
    let chunks = nz.div_ceil(QUIET_CHUNK);
    let run = {
        let (s2, d2) = (Arc::clone(sys), Arc::clone(&dec));
        move |c: usize| -> Vec<Quiet> {
            let mut sums = vec![0.0; 3 * n];
            (c * QUIET_CHUNK..((c + 1) * QUIET_CHUNK).min(nz))
                .map(|k| {
                    classify(
                        n,
                        &s2.b[k * n * n..(k + 1) * n * n],
                        &d2,
                        delta,
                        &mut sums,
                    )
                })
                .collect()
        }
    };
    let parts: Vec<Vec<Quiet>> = match pool {
        Some(pool) if chunks > 1 => map_chunks(pool, chunks, run),
        _ => (0..chunks).map(run).collect(),
    };
    parts.into_iter().flatten().collect()
}

/// Zones per task of the quiet test.
const QUIET_CHUNK: usize = 256;

/// The kind of one zone's block `b` (see [`quiet_zones`]); `sums` holds
/// `3 n` work values.
fn classify(
    n: usize,
    b: &[f64],
    dec: &Dec,
    delta: f64,
    sums: &mut [f64],
) -> Quiet {
    let a = dec.a();
    // A burning zone has a diagonal entry beyond delta outside the decay
    // part (a species it destroys): leave at the first one, before any
    // sums (the off-diagonal part is mostly zeros).
    if (0..n).any(|i| !dec.in_a[i] && (b[i * n + i] - 1.0).abs() > delta) {
        return Quiet::Dense;
    }
    sums.fill(0.0);
    let (rows, rest) = sums.split_at_mut(n);
    let (rows_out, cols_out) = rest.split_at_mut(n);
    for j in 0..n {
        for i in 0..n {
            let v = (b[j * n + i] - if i == j { 1.0 } else { 0.0 }).abs();
            rows[i] += v;
            if !(dec.in_a[i] && dec.in_a[j]) {
                rows_out[i] += v;
                cols_out[j] += v;
            }
        }
    }
    let ok = |s: &f64| *s <= delta;
    if rows.iter().all(ok) {
        return Quiet::Identity;
    }
    if a == 0 || !(rows_out.iter().all(ok) && cols_out.iter().all(ok)) {
        return Quiet::Dense;
    }
    let equal = dec.idx.iter().enumerate().all(|(v, &j)| {
        dec.idx
            .iter()
            .enumerate()
            .all(|(u, &i)| b[j * n + i].to_bits() == dec.c[v * a + u].to_bits())
    });
    if equal {
        Quiet::Decay
    } else {
        Quiet::Dense
    }
}

/// The two-ended LU solve; returns the solution and the number of quiet
/// zones.
pub(super) fn solve<D: Dim>(
    d: D,
    sys: &Arc<BlockSystem>,
    delta: Option<f64>,
    decay: Option<&DecayBlock>,
    split: bool,
    pool: Option<&Pool>,
) -> Result<(Vec<f64>, usize), BlockFailure> {
    let n = d.n();
    let quiet = quiet_zones(d, sys, delta, decay, pool);
    let n_quiet = quiet.iter().filter(|q| **q != Quiet::Dense).count();
    let (halves, packs) = plan(sys, &quiet, split);
    let dec = Arc::new(Dec::new(n, decay));
    let a = dec.a();
    let (halves, packs, quiet) =
        (Arc::new(halves), Arc::new(packs), Arc::new(quiet));
    // Phase 1: forward elimination of every half, pack by pack.
    let fwd = {
        let (s2, h2, p2, q2, d2) = (
            Arc::clone(sys),
            Arc::clone(&halves),
            Arc::clone(&packs),
            Arc::clone(&quiet),
            Arc::clone(&dec),
        );
        move |c: usize| -> Result<PackOut, BlockFailure> {
            let range = p2[c].clone();
            let lo = h2[range.start].lo;
            let mut o = PackOut::take(n, a, lo, h2[range.end - 1].hi + 1 - lo);
            let mut w = Scratch::new(n, a);
            for i in range {
                eliminate(d, &s2, &q2, &d2, h2[i], &mut o, &mut w)?;
            }
            Ok(o)
        }
    };
    let res: Vec<Result<PackOut, BlockFailure>> = match pool {
        Some(pool) if packs.len() > 1 => map_chunks(pool, packs.len(), fwd),
        _ => (0..packs.len()).map(fwd).collect(),
    };
    let mut outs = Vec::with_capacity(packs.len());
    let mut failed = None;
    for r in res {
        match r {
            Ok(o) => outs.push(o),
            Err(e) => {
                failed.get_or_insert(e);
            }
        }
    }
    if let Some(e) = failed {
        PackOut::give_back(outs);
        return Err(e);
    }
    let outs = Arc::new(outs);
    // Phase 2: meeting zones and back substitution, pack by pack.
    let bwd = {
        let (s2, h2, p2, o2, d2) = (
            Arc::clone(sys),
            Arc::clone(&halves),
            Arc::clone(&packs),
            Arc::clone(&outs),
            Arc::clone(&dec),
        );
        move |c: usize| -> Result<Vec<f64>, BlockFailure> {
            let range = p2[c].clone();
            let x0 = h2[range.start].lo;
            let mut x = vec![0.0; (h2[range.end - 1].hi + 1 - x0) * n];
            let mut w = Scratch::new(n, a);
            let mut dp = vec![0.0; n];
            let mut have: Option<usize> = None;
            for i in range {
                let h = h2[i];
                let top = if h.top { i } else { h.other.unwrap_or(i) };
                if have != Some(top) {
                    meet(d, &s2, &d2, &o2, &h2, top, &mut dp, &mut w)?;
                    have = Some(top);
                }
                back(d, &d2, &o2[h.pack], h, &dp, &mut x, x0, &mut w)?;
            }
            Ok(x)
        }
    };
    let res: Vec<Result<Vec<f64>, BlockFailure>> = match pool {
        Some(pool) if packs.len() > 1 => map_chunks(pool, packs.len(), bwd),
        _ => (0..packs.len()).map(bwd).collect(),
    };
    if let Ok(o) = Arc::try_unwrap(outs) {
        PackOut::give_back(o);
    }
    let mut x = Vec::with_capacity(sys.n_zones() * n);
    for r in res {
        x.extend(r?);
    }
    Ok((x, n_quiet))
}
