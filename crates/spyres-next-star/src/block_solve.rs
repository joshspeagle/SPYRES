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
//! operations of `compose.rs` in the same order (the same bits). [`Kernel::Lu`]
//! keeps the LU factors and solves with them: about 2.7 N^3 flops per zone
//! instead of 4.7 N^3, measured 30 to 40% faster from 22 species on, and
//! equal at 8.
//!
//! **Sizes.** Every kernel is written once over a [`Dim`]: [`Fixed<N>`]
//! makes the size a constant, so the compiler unrolls and drops bounds
//! checks, and [`Dyn`] is the run-time fallback. [`solve`] picks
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
//!   bits. With [`Kernel::Lu`] it runs per segment inside the same parallel
//!   task: below an unmixed face `up_k == 0` and `d_k = D'^{-1}_k r'_k`, so
//!   nothing is added and cancelled. The serial back substitution was the
//!   part that kept 4 threads from scaling.
//!
//! **Failures.** Each pack reports its own singular block or non-finite
//! entry; the error names the lowest failing zone, so it does not depend
//! on the scheduling either.
//!
//! Adapted from a segment solve in the lab scratch (8-species form, four
//! tests), generalised to any N with the LU kernel added.

use std::sync::Arc;

use spyres_next_micro::pool::{map_chunks, Pool};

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

/// The composition block system of one Newton iteration.
#[derive(Debug, Clone)]
pub struct BlockSystem {
    /// Species per zone.
    pub n: usize,
    /// Reaction blocks `B_k`, zone after zone, each `n x n` column-major
    /// (`b[k n^2 + j n + i]` is row `i`, column `j`); length `nz n^2`.
    pub b: Vec<f64>,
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

/// Forward results of one pack, flat per zone: `S_k` (`n^2`), the factor
/// (`n^2`: `D'^{-1}_k` or the LU of `D'_k`), pivots (`n`, LU only) and
/// `r'_k` (`n`).
struct PackOut {
    first: usize,
    s: Vec<f64>,
    f: Vec<f64>,
    piv: Vec<usize>,
    r: Vec<f64>,
}

/// Forward sweep over zones `first..end` (whole segments).
#[allow(clippy::too_many_lines)]
fn forward<D: Dim>(
    d: D,
    kernel: Kernel,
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
        piv: vec![0; if kernel == Kernel::Lu { len * n } else { 0 }],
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
            match kernel {
                Kernel::Inverse => {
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
                Kernel::Lu => {
                    let pp = &out.piv[(q - 1) * n..q * n];
                    for j in 0..n {
                        e.copy_from_slice(&sp[j * n..(j + 1) * n]);
                        lu_solve(d, fp, pp, &mut e);
                        let col = &mut sk[j * n..(j + 1) * n];
                        for i in 0..n {
                            col[i] += lo[k] * e[i];
                        }
                    }
                    e.copy_from_slice(&rp[..n]);
                    lu_solve(d, fp, pp, &mut e);
                    for i in 0..n {
                        rk[i] += lo[k] * e[i];
                    }
                }
            }
        }
        lu.copy_from_slice(sk);
        for i in 0..n {
            lu[i * n + i] += up[k];
        }
        lu_factor(d, &mut lu, &mut piv)
            .map_err(|()| BlockFailure::Singular(k))?;
        let fk = &mut out.f[q * nn..(q + 1) * nn];
        match kernel {
            Kernel::Inverse => {
                for j in 0..n {
                    e.fill(0.0);
                    e[j] = 1.0;
                    lu_solve(d, &lu, &piv, &mut e);
                    fk[j * n..(j + 1) * n].copy_from_slice(&e);
                }
            }
            Kernel::Lu => {
                fk.copy_from_slice(&lu);
                out.piv[q * n..(q + 1) * n].copy_from_slice(&piv);
            }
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

/// Back substitution for [`Kernel::Inverse`] over all zones, serial, reading `d_{k+1}` across
/// unmixed faces as `compose.rs` does.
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

/// Back substitution inside one pack for [`Kernel::Lu`], segment by
/// segment: where the face below zone `k` carries no mixing, `up_k == 0`
/// and `d_k = D'^{-1}_k r'_k` exactly, so each segment starts from
/// `d_{k+1} = 0` instead of adding and cancelling it.
fn backward_local<D: Dim>(
    d: D,
    sys: &BlockSystem,
    o: &PackOut,
) -> Result<Vec<f64>, BlockFailure> {
    let n = d.n();
    let nn = n * n;
    let len = o.r.len() / n.max(1);
    let nz = sys.n_zones();
    let mut x = vec![0.0; len * n];
    let mut next = vec![0.0; n];
    let mut rhs = vec![0.0; n];
    for q in (0..len).rev() {
        let k = o.first + q;
        rhs.copy_from_slice(&o.r[q * n..(q + 1) * n]);
        if k + 1 < nz && coupled(&sys.lo, &sys.up, k + 1) {
            let sq = &o.s[q * nn..(q + 1) * nn];
            for j in 0..n {
                for i in 0..n {
                    rhs[i] -= sq[j * n + i] * next[j];
                }
            }
            lu_solve(
                d,
                &o.f[q * nn..(q + 1) * nn],
                &o.piv[q * n..(q + 1) * n],
                &mut rhs,
            );
            for i in 0..n {
                rhs[i] += next[i];
            }
        } else {
            lu_solve(
                d,
                &o.f[q * nn..(q + 1) * nn],
                &o.piv[q * n..(q + 1) * n],
                &mut rhs,
            );
        }
        if rhs.iter().any(|v| !v.is_finite()) {
            return Err(BlockFailure::NonFinite(k));
        }
        x[q * n..(q + 1) * n].copy_from_slice(&rhs);
        next.copy_from_slice(&rhs);
    }
    Ok(x)
}

/// One pack: the forward sweep, and for [`Kernel::Lu`] also its local back
/// substitution (`Some` solution of the pack's zones).
fn pack<D: Dim>(
    d: D,
    kernel: Kernel,
    sys: &BlockSystem,
    range: (usize, usize),
) -> PackResult {
    let o = forward(d, kernel, sys, range)?;
    let x = match kernel {
        Kernel::Inverse => None,
        Kernel::Lu => Some(backward_local(d, sys, &o)?),
    };
    Ok((o, x))
}

/// What one pack returns: its forward results and, for [`Kernel::Lu`], its
/// solution.
type PackResult = Result<(PackOut, Option<Vec<f64>>), BlockFailure>;

fn solve_dim<D: Dim>(
    d: D,
    sys: &Arc<BlockSystem>,
    kernel: Kernel,
    pool: Option<&Pool>,
) -> Result<Vec<f64>, BlockFailure> {
    let nz = sys.n_zones();
    let pk = packs(&sys.lo, &sys.up);
    let results: Vec<PackResult> = match pool {
        Some(pool) if pk.len() > 1 => {
            let (pk2, s2) = (Arc::new(pk.clone()), Arc::clone(sys));
            map_chunks(pool, pk.len(), move |c| pack(d, kernel, &s2, pk2[c]))
        }
        _ => pk.iter().map(|&p| pack(d, kernel, sys, p)).collect(),
    };
    // First failing pack in zone order (the same for any thread count).
    let mut outs = Vec::with_capacity(results.len());
    for res in results {
        outs.push(res?);
    }
    match kernel {
        Kernel::Lu => {
            Ok(outs.into_iter().filter_map(|(_, x)| x).flatten().collect())
        }
        Kernel::Inverse => {
            let outs: Vec<PackOut> = outs.into_iter().map(|(o, _)| o).collect();
            backward(d, &outs, nz)
        }
    }
}

/// Solves the composition block system for the Newton correction `d`
/// (zone after zone, length `nz n`).
///
/// `pool` runs the packs of segments in parallel; `None` runs them in
/// order. The result is the same bits either way and for any thread count.
///
/// # Errors
/// [`BlockFailure`] at the lowest failing zone.
///
/// # Panics
/// When the lengths of `sys` do not match `n` and the zone count.
pub fn solve(
    sys: &Arc<BlockSystem>,
    kernel: Kernel,
    pool: Option<&Pool>,
) -> Result<Vec<f64>, BlockFailure> {
    let (n, nz) = (sys.n, sys.n_zones());
    assert!(
        sys.up.len() == nz
            && sys.b.len() == nz * n * n
            && sys.r.len() == nz * n,
        "block system lengths do not match n = {n}, nz = {nz}"
    );
    match n {
        8 => solve_dim(Fixed::<8>, sys, kernel, pool),
        18 => solve_dim(Fixed::<18>, sys, kernel, pool),
        21 => solve_dim(Fixed::<21>, sys, kernel, pool),
        22 => solve_dim(Fixed::<22>, sys, kernel, pool),
        _ => solve_dim(Dyn(n), sys, kernel, pool),
    }
}

/// [`solve`] with the run-time size forced, for tests and measurements of
/// the fixed-size paths.
///
/// # Errors
/// As [`solve`].
#[doc(hidden)]
pub fn solve_dyn(
    sys: &Arc<BlockSystem>,
    kernel: Kernel,
    pool: Option<&Pool>,
) -> Result<Vec<f64>, BlockFailure> {
    solve_dim(Dyn(sys.n), sys, kernel, pool)
}

#[cfg(test)]
mod tests;
