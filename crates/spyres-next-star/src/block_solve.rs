// SPDX-License-Identifier: GPL-3.0-or-later
//! The block solve of the composition Newton step for any number of
//! species (`#2228`, N-species design).
//!
//! The system has diagonal blocks `D_k = B_k + (lo_k + up_k) I`, with the
//! reaction block `B_k = I - dt J_k`, and scalar couplings `-lo_k I` (to
//! zone `k - 1`) and `-up_k I` (to `k + 1`). The elimination is the form
//! without cancellation of [`crate::compose`] (`#2222`): the eliminated
//! block is kept as `S_k = D'_k - up_k I`,
//!   `S_k = B_k + lo_k (S_{k-1} + up_{k-1} I)^{-1} S_{k-1}`,
//!   `r'_k = r_k + lo_k D'^{-1}_{k-1} r'_{k-1}`,
//! and the back substitution is `d_k = d_{k+1} + D'^{-1}_k (r'_k - S_k
//! d_{k+1})`.
//!
//! **Kernels.** [`Kernel::Inverse`] forms `D'^{-1}_k` explicitly, with the
//! operations of `compose.rs` in the same order (the same bits), and is
//! kept as the bit reference. [`Kernel::Lu`] keeps the LU factors (about
//! 2.7 N^3 flops per zone instead of 4.7 N^3), eliminates each segment
//! from both ends toward a meeting zone, and can treat quiet zones (no
//! measurable burning) as the identity; see `two_ended.rs`.
//!
//! **Sizes.** Every kernel is written once over a [`Dim`]: [`Fixed<N>`]
//! makes the size a constant, so the compiler unrolls and drops bounds
//! checks, and [`Dyn`] is the run-time fallback. [`solve_with`] picks
//! `Fixed<8>`, `Fixed<18>`, `Fixed<21>` or `Fixed<22>` from the species
//! count and `Dyn` for any other. The two give the same bits.
//!
//! **Segments.** Where a face carries no mixing (`lo_k == 0` and `up_{k-1}
//! == 0` exactly, as assembled), zone `k` takes nothing from `k - 1` in the
//! forward sweep. In `compose.rs` the update with `lo_k` still ran there and
//! added `0 * v`, which changes nothing but the sign of a zero and spreads a
//! NaN; here it is skipped. The forward sweep then splits into independent
//! segments, one per run of mixed faces: a radiative interior is mostly
//! single zones, a convective region one long segment.
//! - Segments are factored in parallel, in packs of whole segments formed
//!   from the zone count and the mixing pattern only, never from the
//!   thread count.
//! - Each zone's arithmetic is the same whichever pack or thread runs it,
//!   so the result is the same for every thread count.
//! - With [`Kernel::Inverse`] the back substitution stays serial and reads
//!   `d_{k+1}` across unmixed faces too, as `compose.rs` does, to keep its
//!   bits. With [`Kernel::Lu`] it runs per half segment in parallel, from
//!   the meeting zone outward; across an unmixed face nothing is added and
//!   cancelled.
//!
//! **Failures.** Each pack reports its own singular block or non-finite
//! entry with its zone; the first failing pack in zone order is reported,
//! so the error does not depend on the scheduling either.
//!
//! Adapted from a segment solve in the lab scratch (8-species form, four
//! tests), generalised to any N with the LU kernel added.

use std::sync::Arc;

use spyres_next_micro::pool::{map_chunks, Pool};

mod two_ended;

/// Zones per parallel pack of segments (a pack holds whole segments).
const PACK_ZONES: usize = 64;

/// A size known at compile time ([`Fixed`]) or at run time ([`Dyn`]).
pub trait Dim: Copy + Send + Sync + 'static {
    /// The number of species.
    fn n(self) -> usize;
}

/// A size fixed at compile time.
#[derive(Debug, Clone, Copy)]
pub struct Fixed<const N: usize>;

impl<const N: usize> Dim for Fixed<N> {
    #[inline]
    fn n(self) -> usize {
        N
    }
}

/// A size known at run time.
#[derive(Debug, Clone, Copy)]
pub struct Dyn(pub usize);

impl Dim for Dyn {
    #[inline]
    fn n(self) -> usize {
        self.0
    }
}

/// How the diagonal blocks are used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kernel {
    /// Explicit inverses, the operations of `compose.rs` (same bits).
    Inverse,
    /// LU factors and triangular solves.
    Lu,
}

/// Why the block solve stopped, at which zone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockFailure {
    /// A diagonal block could not be factored.
    Singular(usize),
    /// A factor, an eliminated right-hand side or the solution is not
    /// finite.
    NonFinite(usize),
}

/// A run of `n x n` blocks indexed as one flat array, stored in parts of
/// whole blocks so that a producer working chunk by chunk can hand its
/// parts over without concatenating them (`#2228`). Every part but the
/// last has the same length; a slice index must lie inside one part,
/// which a range within one block always does.
#[derive(Debug, Clone, Default)]
pub struct Blocks {
    /// Elements per part (all but the last part).
    per: usize,
    parts: Vec<Vec<f64>>,
    len: usize,
}

impl Blocks {
    /// Blocks from parts that each hold whole blocks of `block` entries
    /// (`n^2`; `1` when the block size is not known at the call).
    ///
    /// # Panics
    ///
    /// Panics when `block` is zero, when a part is not a whole number of
    /// blocks, when a part other than the last differs in length from the
    /// first, or when the last part is longer than the first.
    #[must_use]
    pub fn from_parts(parts: Vec<Vec<f64>>, block: usize) -> Self {
        assert!(block > 0, "block size must be positive");
        let per = parts.first().map_or(0, Vec::len);
        assert!(
            parts.iter().all(|p| p.len() % block == 0),
            "every block part must hold whole blocks of {block} entries"
        );
        if let Some((last, init)) = parts.split_last() {
            assert!(
                init.iter().all(|p| p.len() == per),
                "block parts other than the last must have equal length"
            );
            assert!(
                last.len() <= per,
                "the last block part must not be longer than the others"
            );
        }
        let len = parts.iter().map(Vec::len).sum();
        Self {
            per: per.max(1),
            parts,
            len,
        }
    }

    /// Number of elements.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether there are no elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn locate(&self, i: usize) -> (usize, usize) {
        (i / self.per, i % self.per)
    }

    fn range(&self, r: &std::ops::Range<usize>) -> (usize, usize, usize) {
        let (p, a) = self.locate(r.start);
        let b = a + (r.end - r.start);
        assert!(
            b <= self.parts.get(p).map_or(0, Vec::len) || r.is_empty(),
            "block range {r:?} crosses a part boundary"
        );
        (p, a, b)
    }
}

impl From<Vec<f64>> for Blocks {
    fn from(v: Vec<f64>) -> Self {
        Self::from_parts(vec![v], 1)
    }
}

impl std::ops::Index<usize> for Blocks {
    type Output = f64;
    fn index(&self, i: usize) -> &f64 {
        let (p, a) = self.locate(i);
        &self.parts[p][a]
    }
}

impl std::ops::IndexMut<usize> for Blocks {
    fn index_mut(&mut self, i: usize) -> &mut f64 {
        let (p, a) = self.locate(i);
        &mut self.parts[p][a]
    }
}

impl std::ops::Index<std::ops::Range<usize>> for Blocks {
    type Output = [f64];
    fn index(&self, r: std::ops::Range<usize>) -> &[f64] {
        if r.is_empty() {
            return &[];
        }
        let (p, a, b) = self.range(&r);
        &self.parts[p][a..b]
    }
}

impl std::ops::IndexMut<std::ops::Range<usize>> for Blocks {
    fn index_mut(&mut self, r: std::ops::Range<usize>) -> &mut [f64] {
        if r.is_empty() {
            return &mut [];
        }
        let (p, a, b) = self.range(&r);
        &mut self.parts[p][a..b]
    }
}

/// The composition block system of one Newton iteration.
#[derive(Debug, Clone)]
pub struct BlockSystem {
    /// Species per zone.
    pub n: usize,
    /// Reaction blocks `B_k`, zone after zone, each `n x n` column-major
    /// (`b[k n^2 + j n + i]` is row `i`, column `j`); length `nz n^2`.
    pub b: Blocks,
    /// Coupling to the zone above, `lo_k` (`lo_0` unused); length `nz`.
    pub lo: Vec<f64>,
    /// Coupling to the zone below, `up_k` (`up_{nz-1}` unused); length `nz`.
    pub up: Vec<f64>,
    /// Right-hand side, zone after zone; length `nz n`.
    pub r: Vec<f64>,
}

impl BlockSystem {
    /// Number of zones.
    #[must_use]
    pub fn n_zones(&self) -> usize {
        self.lo.len()
    }
}

/// Whether the face between `k - 1` and `k` carries mixing.
#[inline]
fn coupled(lo: &[f64], up: &[f64], k: usize) -> bool {
    #[allow(clippy::float_cmp)]
    let unmixed = lo[k] == 0.0 && up[k - 1] == 0.0;
    !unmixed
}

/// Packs of whole segments, from the zone count and the mixing pattern
/// only: a new pack starts at an unmixed face once the current one holds
/// at least [`PACK_ZONES`] zones.
fn packs(lo: &[f64], up: &[f64]) -> Vec<(usize, usize)> {
    let nz = lo.len();
    let mut out = Vec::new();
    let mut start = 0;
    for k in 1..nz {
        if !coupled(lo, up, k) && k - start >= PACK_ZONES {
            out.push((start, k));
            start = k;
        }
    }
    if nz > 0 {
        out.push((start, nz));
    }
    out
}

/// LU factorisation with partial pivoting in place, `crate::dense`'s
/// operations in the same order.
#[inline]
fn lu_factor<D: Dim>(d: D, a: &mut [f64], piv: &mut [usize]) -> Result<(), ()> {
    let n = d.n();
    let a = &mut a[..n * n];
    let piv = &mut piv[..n];
    for j in 0..n {
        let mut p = j;
        let mut best = a[j * n + j].abs();
        for i in j + 1..n {
            let v = a[j * n + i].abs();
            if v > best {
                best = v;
                p = i;
            }
        }
        if best == 0.0 || !best.is_finite() {
            return Err(());
        }
        piv[j] = p;
        if p != j {
            for c in 0..n {
                a.swap(c * n + j, c * n + p);
            }
        }
        let dj = a[j * n + j];
        for i in j + 1..n {
            a[j * n + i] /= dj;
        }
        let (left, right) = a.split_at_mut((j + 1) * n);
        let colj = &left[j * n..];
        for c in 0..n - j - 1 {
            let col = &mut right[c * n..(c + 1) * n];
            let f = col[j];
            if f != 0.0 {
                for i in j + 1..n {
                    col[i] -= colj[i] * f;
                }
            }
        }
    }
    Ok(())
}

/// Solves `A x = b` in place with the factors of [`lu_factor`].
#[inline]
fn lu_solve<D: Dim>(d: D, lu: &[f64], piv: &[usize], b: &mut [f64]) {
    let n = d.n();
    let lu = &lu[..n * n];
    let b = &mut b[..n];
    for (j, &p) in piv[..n].iter().enumerate() {
        b.swap(j, p);
    }
    for j in 0..n {
        let bj = b[j];
        if bj != 0.0 {
            let col = &lu[j * n..(j + 1) * n];
            for i in j + 1..n {
                b[i] -= col[i] * bj;
            }
        }
    }
    for j in (0..n).rev() {
        b[j] /= lu[j * n + j];
        let bj = b[j];
        if bj != 0.0 {
            let col = &lu[j * n..(j + 1) * n];
            for i in 0..j {
                b[i] -= col[i] * bj;
            }
        }
    }
}

/// Forward results of one pack, flat per zone: `S_k` (`n^2`),
/// `D'^{-1}_k` (`n^2`) and `r'_k` (`n`).
#[derive(Debug)]
struct PackOut {
    first: usize,
    s: Vec<f64>,
    f: Vec<f64>,
    r: Vec<f64>,
}

/// Forward sweep of [`Kernel::Inverse`] over zones `first..end` (whole
/// segments), the operations of `compose.rs`.
fn forward<D: Dim>(
    d: D,
    sys: &BlockSystem,
    (first, end): (usize, usize),
) -> Result<PackOut, BlockFailure> {
    let n = d.n();
    let nn = n * n;
    let len = end - first;
    let mut out = PackOut {
        first,
        s: vec![0.0; len * nn],
        f: vec![0.0; len * nn],
        r: vec![0.0; len * n],
    };
    let mut piv = vec![0_usize; n];
    let mut lu = vec![0.0; nn];
    let mut e = vec![0.0; n];
    let mut add = vec![0.0; n];
    let (lo, up) = (&sys.lo, &sys.up);
    for k in first..end {
        let q = k - first;
        let (s_done, s_rest) = out.s.split_at_mut(q * nn);
        let sk = &mut s_rest[..nn];
        sk.copy_from_slice(&sys.b[k * nn..(k + 1) * nn]);
        let (r_done, r_rest) = out.r.split_at_mut(q * n);
        let rk = &mut r_rest[..n];
        rk.copy_from_slice(&sys.r[k * n..(k + 1) * n]);
        if q > 0 && coupled(lo, up, k) {
            let sp = &s_done[(q - 1) * nn..];
            let rp = &r_done[(q - 1) * n..];
            let fp = &out.f[(q - 1) * nn..q * nn];
            // compose.rs: v = sum_l p[l n + i] sp[j n + l], then
            // cur += lo v; add[i] += p[j n + i] r[j] (j outer).
            for j in 0..n {
                for i in 0..n {
                    let mut v = 0.0;
                    for l in 0..n {
                        v += fp[l * n + i] * sp[j * n + l];
                    }
                    sk[j * n + i] += lo[k] * v;
                }
            }
            add.fill(0.0);
            for j in 0..n {
                for i in 0..n {
                    add[i] += fp[j * n + i] * rp[j];
                }
            }
            for i in 0..n {
                rk[i] += lo[k] * add[i];
            }
        }
        lu.copy_from_slice(sk);
        for i in 0..n {
            lu[i * n + i] += up[k];
        }
        lu_factor(d, &mut lu, &mut piv)
            .map_err(|()| BlockFailure::Singular(k))?;
        let fk = &mut out.f[q * nn..(q + 1) * nn];
        for j in 0..n {
            e.fill(0.0);
            e[j] = 1.0;
            lu_solve(d, &lu, &piv, &mut e);
            fk[j * n..(j + 1) * n].copy_from_slice(&e);
        }
        let bad = fk
            .iter()
            .chain(sk.iter())
            .chain(rk.iter())
            .any(|v| !v.is_finite());
        if bad {
            return Err(BlockFailure::NonFinite(k));
        }
    }
    Ok(out)
}

/// Back substitution for [`Kernel::Inverse`] over all zones, serial,
/// reading `d_{k+1}` across unmixed faces as `compose.rs` does.
fn backward<D: Dim>(
    d: D,
    outs: &[PackOut],
    nz: usize,
) -> Result<Vec<f64>, BlockFailure> {
    let n = d.n();
    let nn = n * n;
    let mut x = vec![0.0; nz * n];
    let mut next = vec![0.0; n];
    let mut rhs = vec![0.0; n];
    let mut dk = vec![0.0; n];
    for o in outs.iter().rev() {
        let len = o.r.len() / n.max(1);
        for q in (0..len).rev() {
            let k = o.first + q;
            let sq = &o.s[q * nn..(q + 1) * nn];
            let fq = &o.f[q * nn..(q + 1) * nn];
            rhs.copy_from_slice(&o.r[q * n..(q + 1) * n]);
            for j in 0..n {
                for i in 0..n {
                    rhs[i] -= sq[j * n + i] * next[j];
                }
            }
            dk.copy_from_slice(&next);
            for j in 0..n {
                for i in 0..n {
                    dk[i] += fq[j * n + i] * rhs[j];
                }
            }
            if dk.iter().any(|v| !v.is_finite()) {
                return Err(BlockFailure::NonFinite(k));
            }
            x[k * n..(k + 1) * n].copy_from_slice(&dk);
            next.copy_from_slice(&dk);
        }
    }
    Ok(x)
}

fn solve_inverse<D: Dim>(
    d: D,
    sys: &Arc<BlockSystem>,
    pool: Option<&Pool>,
) -> Result<Vec<f64>, BlockFailure> {
    let nz = sys.n_zones();
    let pk = packs(&sys.lo, &sys.up);
    let results: Vec<Result<PackOut, BlockFailure>> = match pool {
        Some(pool) if pk.len() > 1 => {
            let (pk2, s2) = (Arc::new(pk.clone()), Arc::clone(sys));
            map_chunks(pool, pk.len(), move |c| forward(d, &s2, pk2[c]))
        }
        _ => pk.iter().map(|&p| forward(d, sys, p)).collect(),
    };
    // Lowest failing zone first (packs are in zone order).
    let mut outs = Vec::with_capacity(results.len());
    for res in results {
        outs.push(res?);
    }
    backward(d, &outs, nz)
}

/// Solves for one right-hand side (length `nz n`) with the factors of
/// [`forward`]. Unlike [`backward`], an unmixed face passes nothing on.
fn solve_column<D: Dim>(
    d: D,
    (lo, up): (&[f64], &[f64]),
    outs: &[PackOut],
    r: &[f64],
) -> Vec<f64> {
    let n = d.n();
    let nn = n * n;
    let nz = lo.len();
    let mut x = r.to_vec();
    for o in outs {
        for q in 1..o.r.len() / n.max(1) {
            let k = o.first + q;
            if !coupled(lo, up, k) {
                continue;
            }
            let fp = &o.f[(q - 1) * nn..q * nn];
            let (done, rest) = x.split_at_mut(k * n);
            let rp = &done[(k - 1) * n..];
            for j in 0..n {
                let v = lo[k] * rp[j];
                for i in 0..n {
                    rest[i] += fp[j * n + i] * v;
                }
            }
        }
    }
    let mut next = vec![0.0; n];
    let mut rhs = vec![0.0; n];
    for o in outs.iter().rev() {
        for q in (0..o.r.len() / n.max(1)).rev() {
            let k = o.first + q;
            if k + 1 == nz || !coupled(lo, up, k + 1) {
                next.fill(0.0);
            }
            let sq = &o.s[q * nn..(q + 1) * nn];
            let fq = &o.f[q * nn..(q + 1) * nn];
            let xk = &mut x[k * n..(k + 1) * n];
            rhs.copy_from_slice(xk);
            for j in 0..n {
                for i in 0..n {
                    rhs[i] -= sq[j * n + i] * next[j];
                }
            }
            xk.copy_from_slice(&next);
            for j in 0..n {
                for i in 0..n {
                    xk[i] += fq[j * n + i] * rhs[j];
                }
            }
            next.copy_from_slice(xk);
        }
    }
    x
}

fn forward_all<D: Dim>(
    d: D,
    sys: &Arc<BlockSystem>,
    pool: Option<&Pool>,
) -> Result<Vec<PackOut>, BlockFailure> {
    let pk = packs(&sys.lo, &sys.up);
    let outs: Vec<Result<PackOut, BlockFailure>> = match pool {
        Some(pool) if pk.len() > 1 => {
            let (pk2, s2) = (Arc::new(pk.clone()), Arc::clone(sys));
            map_chunks(pool, pk.len(), move |c| forward(d, &s2, pk2[c]))
        }
        _ => pk.iter().map(|&p| forward(d, sys, p)).collect(),
    };
    outs.into_iter().collect()
}

/// The factors of a [`BlockSystem`], kept to solve for further right-hand
/// sides. Every zone is treated in full (no quiet zones).
#[derive(Debug)]
pub struct Factored {
    n: usize,
    lo: Vec<f64>,
    up: Vec<f64>,
    outs: Vec<PackOut>,
}

impl Factored {
    /// Factorises `sys`; `sys.r` does not enter the factors.
    ///
    /// # Errors
    /// [`BlockFailure`] with the zone that failed.
    ///
    /// # Panics
    /// When the lengths do not match `n` and the zone count.
    pub fn new(
        sys: &Arc<BlockSystem>,
        pool: Option<&Pool>,
    ) -> Result<Self, BlockFailure> {
        let (n, nz) = (sys.n, sys.n_zones());
        assert!(
            sys.up.len() == nz
                && sys.b.len() == nz * n * n
                && sys.r.len() == nz * n,
            "block system lengths do not match n = {n}, nz = {nz}"
        );
        let outs = match n {
            8 => forward_all(Fixed::<8>, sys, pool),
            21 => forward_all(Fixed::<21>, sys, pool),
            22 => forward_all(Fixed::<22>, sys, pool),
            _ => forward_all(Dyn(n), sys, pool),
        }?;
        Ok(Self {
            n,
            lo: sys.lo.clone(),
            up: sys.up.clone(),
            outs,
        })
    }

    /// Species per zone.
    #[must_use]
    pub const fn n(&self) -> usize {
        self.n
    }

    /// The mixing coefficients `(lo, up)` of each zone (dimensionless).
    #[must_use]
    pub fn mixing(&self) -> (&[f64], &[f64]) {
        (&self.lo, &self.up)
    }

    /// The solution for the right-hand side `r` (`nz n`, zone after zone).
    /// A non-finite `r` gives a non-finite solution.
    ///
    /// # Panics
    /// When the length of `r` is not `nz n`.
    #[must_use]
    pub fn solve(&self, r: &[f64]) -> Vec<f64> {
        assert_eq!(r.len(), self.lo.len() * self.n, "right-hand side length");
        let faces = (&self.lo[..], &self.up[..]);
        match self.n {
            8 => solve_column(Fixed::<8>, faces, &self.outs, r),
            21 => solve_column(Fixed::<21>, faces, &self.outs, r),
            22 => solve_column(Fixed::<22>, faces, &self.outs, r),
            n => solve_column(Dyn(n), faces, &self.outs, r),
        }
    }
}

/// A block of rates that do not depend on temperature or density (beta
/// decays), the same in every zone of one solve.
#[derive(Debug, Clone, PartialEq)]
pub struct DecayBlock {
    /// Species of the block (distinct, each `< n`).
    pub species: Vec<usize>,
    /// The `species x species` part of `B_k = I - dt J_k` that a zone with
    /// only these rates has, column-major; a zone is quiet only when its
    /// part equals this bit for bit.
    pub block: Vec<f64>,
}

/// How to solve.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// The kernel.
    pub kernel: Kernel,
    /// Quiet-zone threshold `delta` on the row sums of `B_k - I` (that is
    /// of `dt J_k`); `None` treats every zone in full. Only with
    /// [`Kernel::Lu`].
    pub quiet: Option<f64>,
    /// Use the run-time size even where a fixed one exists (tests and
    /// measurements).
    pub force_dyn: bool,
    /// [`Kernel::Lu`]: eliminate each segment from both ends (default);
    /// `false` eliminates from the top only (measurements).
    pub two_ended: bool,
    /// A decay block kept exactly in quiet zones (with `quiet` only).
    pub decay: Option<DecayBlock>,
}

impl Settings {
    /// The given kernel, no quiet zones, fixed sizes where available.
    #[must_use]
    pub fn new(kernel: Kernel) -> Self {
        Settings {
            kernel,
            quiet: None,
            force_dyn: false,
            two_ended: true,
            decay: None,
        }
    }
}

/// A solution and what the solve did.
#[derive(Debug, Clone, PartialEq)]
pub struct Solution {
    /// The correction, zone after zone; length `nz n`.
    pub d: Vec<f64>,
    /// Zones solved with the identity in place of their reaction block.
    pub quiet_zones: usize,
}

fn dispatch<D: Dim>(
    d: D,
    sys: &Arc<BlockSystem>,
    set: &Settings,
    pool: Option<&Pool>,
) -> Result<Solution, BlockFailure> {
    match set.kernel {
        Kernel::Inverse => Ok(Solution {
            d: solve_inverse(d, sys, pool)?,
            quiet_zones: 0,
        }),
        Kernel::Lu => {
            let (x, q) = two_ended::solve(
                d,
                sys,
                set.quiet,
                set.decay.as_ref(),
                set.two_ended,
                pool,
            )?;
            Ok(Solution {
                d: x,
                quiet_zones: q,
            })
        }
    }
}

/// Solves the composition block system for the Newton correction.
///
/// `pool` runs the packs in parallel; `None` runs them in order. The
/// result is the same bits either way and for any thread count. With
/// [`Kernel::Lu`], `lo_0` and `up_{nz-1}` must be zero (no flux through
/// the surface or the centre); [`Kernel::Inverse`] adds `up_{nz-1}` to the
/// last block as `compose.rs` does.
///
/// # Errors
/// [`BlockFailure`] with the zone that failed.
///
/// # Panics
/// When the lengths of `sys` do not match `n` and the zone count, or when
/// a quiet threshold is given with [`Kernel::Inverse`].
pub fn solve_with(
    sys: &Arc<BlockSystem>,
    set: &Settings,
    pool: Option<&Pool>,
) -> Result<Solution, BlockFailure> {
    let (n, nz) = (sys.n, sys.n_zones());
    assert!(
        sys.up.len() == nz
            && sys.b.len() == nz * n * n
            && sys.r.len() == nz * n,
        "block system lengths do not match n = {n}, nz = {nz}"
    );
    assert!(
        set.quiet.is_none() || set.kernel == Kernel::Lu,
        "quiet zones need the LU kernel"
    );
    if let Some(dec) = &set.decay {
        let a = dec.species.len();
        let mut seen = vec![false; n];
        assert!(
            set.quiet.is_some()
                && dec.block.len() == a * a
                && dec.species.iter().all(|&i| i < n && !std::mem::replace(&mut seen[i], true)),
            "decay block needs a quiet threshold, distinct species < n and an a x a block"
        );
    }
    if set.force_dyn {
        return dispatch(Dyn(n), sys, set, pool);
    }
    match n {
        4 => dispatch(Fixed::<4>, sys, set, pool),
        8 => dispatch(Fixed::<8>, sys, set, pool),
        9 => dispatch(Fixed::<9>, sys, set, pool),
        10 => dispatch(Fixed::<10>, sys, set, pool),
        11 => dispatch(Fixed::<11>, sys, set, pool),
        12 => dispatch(Fixed::<12>, sys, set, pool),
        13 => dispatch(Fixed::<13>, sys, set, pool),
        16 => dispatch(Fixed::<16>, sys, set, pool),
        18 => dispatch(Fixed::<18>, sys, set, pool),
        21 => dispatch(Fixed::<21>, sys, set, pool),
        22 => dispatch(Fixed::<22>, sys, set, pool),
        24 => dispatch(Fixed::<24>, sys, set, pool),
        25 => dispatch(Fixed::<25>, sys, set, pool),
        26 => dispatch(Fixed::<26>, sys, set, pool),
        29 => dispatch(Fixed::<29>, sys, set, pool),
        _ => dispatch(Dyn(n), sys, set, pool),
    }
}

/// [`solve_with`] for a kernel without quiet zones; returns the correction.
///
/// # Errors
/// As [`solve_with`].
pub fn solve(
    sys: &Arc<BlockSystem>,
    kernel: Kernel,
    pool: Option<&Pool>,
) -> Result<Vec<f64>, BlockFailure> {
    solve_with(sys, &Settings::new(kernel), pool).map(|s| s.d)
}

#[cfg(test)]
mod tests;
