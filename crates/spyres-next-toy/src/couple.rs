// SPDX-License-Identifier: GPL-3.0-or-later
//! Probe (`#2226`, task A): burning and convective mixing solved together
//! as one implicit system per step, by SDIRK2 (two stages, `gamma = 1 -
//! 1/sqrt 2`) or by backward Euler, instead of split into a burn and a
//! mixing operator.
//!
//! For molar abundances `y_k` (mol g^-1) of cell `k` the system is
//! `dy_k/dt = R(y_k; rho_k(t), T_k(t)) + [a_k (y_{k-1} - y_k) -
//! a_{k+1} (y_k - y_{k+1})] / dm_k`, with `a_k = (4 pi r^2 rho)^2 D /
//! dm_bar` at face `k` (as in [`crate::mixing`]) and `rho, T` on the
//! linear path from the start to the predicted end structure. Each implicit
//! stage `y - gamma h f(y) = b` is solved by Newton iteration. The linear
//! systems are block tridiagonal (blocks of `N_SPECIES`); they are
//! eliminated in the "excess" form of [`crate::mixing`]'s scalar solver,
//! generalised to blocks, so that mixing coefficients of order `1e27`
//! inside a convective core do not swamp the burning blocks.
//!
//! Mixing coefficients come from the start-of-step composition at the
//! middle of the structure path. A stage that fails to converge, or leaves
//! a mass fraction below `-1e-10`, falls back to backward Euler over the
//! whole step (counted). Selected for arm x1 by `PTIME_COUPLE=sdirk2` or
//! `PTIME_COUPLE=be`; a probe switch, not an interface.

use spyres_next_engine::error::{EngineError, MicroError};
use spyres_next_engine::state::State;
use spyres_next_num::{CostCounters, MathPolicy, WorkEvent};

use crate::consts::FOUR_PI;
use crate::dense::{lu_factor, lu_solve};
use crate::mlt::Convection;
use crate::network::{molar, rhs_and_jacobian, T_MAX};
use crate::profile::FaceProfile;
use crate::species::{A, N_SPECIES};

const N: usize = N_SPECIES;
type Block = [f64; N * N];
type Vector = [f64; N];

/// Which coupled integrator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoupleMode {
    /// Split operators (no coupling).
    Off,
    /// Coupled backward Euler.
    Be,
    /// Coupled SDIRK2.
    Sdirk2,
}

/// The mode selected by `PTIME_COUPLE`.
#[must_use]
pub fn mode() -> CoupleMode {
    match std::env::var("PTIME_COUPLE").as_deref() {
        Ok("be") => CoupleMode::Be,
        Ok("sdirk2") => CoupleMode::Sdirk2,
        _ => CoupleMode::Off,
    }
}

/// Counters of the coupled solve.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CoupleStats {
    /// Steps that fell back to backward Euler.
    pub fallbacks: u64,
    /// Newton iterations over all stages.
    pub iterations: u64,
    /// Tiny negative abundances set to zero.
    pub clips: u64,
}

/// Inverse of a column-major block (`None` if singular).
fn inverse(b: &Block) -> Option<Block> {
    let mut lu = *b;
    let mut piv = [0usize; N];
    lu_factor(&mut lu, N, &mut piv).ok()?;
    let mut inv = [0.0; N * N];
    for j in 0..N {
        let mut e = [0.0; N];
        e[j] = 1.0;
        lu_solve(&lu, N, &piv, &mut e);
        inv[j * N..(j + 1) * N].copy_from_slice(&e);
    }
    Some(inv)
}

/// `m v` for a column-major block.
fn mat_vec(m: &Block, v: &Vector) -> Vector {
    let mut out = [0.0; N];
    for j in 0..N {
        for i in 0..N {
            out[i] += m[j * N + i] * v[j];
        }
    }
    out
}

/// `p q` for column-major blocks.
fn mat_mat(p: &Block, q: &Block) -> Block {
    let mut out = [0.0; N * N];
    for j in 0..N {
        for k in 0..N {
            let qkj = q[j * N + k];
            for i in 0..N {
                out[j * N + i] += p[k * N + i] * qkj;
            }
        }
    }
    out
}

/// Solves `-lo_k x_{k-1} + (D_k + (lo_k + up_k) I) x_k - up_k x_{k+1} =
/// r_k` in place of `r`, with `lo, up >= 0`, eliminating in excess form:
/// `E_k = D_k + lo_k E_{k-1} B_{k-1}^{-1}`, `B_k = up_k I + E_k`.
fn block_thomas(
    d: &[Block],
    lo: &[f64],
    up: &[f64],
    r: &mut [Vector],
) -> Option<()> {
    let nz = d.len();
    let mut binv: Vec<Block> = Vec::with_capacity(nz);
    let mut e_prev: Block = [0.0; N * N];
    for k in 0..nz {
        let mut e = d[k];
        if k > 0 && lo[k] != 0.0 {
            let t = mat_mat(&e_prev, &binv[k - 1]);
            for (v, w) in e.iter_mut().zip(t) {
                *v += lo[k] * w;
            }
        }
        let mut b = e;
        for i in 0..N {
            b[i * N + i] += up[k];
        }
        binv.push(inverse(&b)?);
        e_prev = e;
    }
    for k in 0..nz {
        let mut rhs = r[k];
        if k > 0 {
            for i in 0..N {
                rhs[i] += lo[k] * r[k - 1][i];
            }
        }
        r[k] = mat_vec(&binv[k], &rhs);
    }
    for k in (0..nz.saturating_sub(1)).rev() {
        let t = mat_vec(&binv[k], &r[k + 1]);
        for i in 0..N {
            r[k][i] += up[k] * t[i];
        }
    }
    Some(())
}

/// One implicit stage `y - gh f(y) = b` at path fraction `s`, from
/// `guess`. Returns the solution and the Newton iteration count.
#[allow(clippy::too_many_arguments)]
fn stage<P: MathPolicy>(
    lr: &[f64],
    lt: &[f64],
    a: &[f64],
    dm: &[f64],
    b: &[Vector],
    gh: f64,
    guess: &[Vector],
) -> Option<(Vec<Vector>, u64)> {
    let nz = dm.len();
    let mut y = guess.to_vec();
    let lo: Vec<f64> = (0..nz).map(|k| gh * a[k] / dm[k]).collect();
    let up: Vec<f64> = (0..nz).map(|k| gh * a[k + 1] / dm[k]).collect();
    for it in 1..=25u64 {
        let mut d = Vec::with_capacity(nz);
        let mut r = Vec::with_capacity(nz);
        for k in 0..nz {
            let (f, jac) = rhs_and_jacobian::<P>(lr[k], lt[k], &y[k]);
            let mut blk = [0.0; N * N];
            let mut res = [0.0; N];
            for i in 0..N {
                let mix_in = if k > 0 {
                    a[k] * (y[k - 1][i] - y[k][i])
                } else {
                    0.0
                };
                let mix_out = if k + 1 < nz {
                    a[k + 1] * (y[k][i] - y[k + 1][i])
                } else {
                    0.0
                };
                let fi = f[i] + (mix_in - mix_out) / dm[k];
                res[i] = -(y[k][i] - b[k][i] - gh * fi);
                for j in 0..N {
                    blk[j * N + i] = -gh * jac[j * N + i];
                }
                blk[i * N + i] += 1.0;
            }
            d.push(blk);
            r.push(res);
        }
        block_thomas(&d, &lo, &up, &mut r)?;
        let mut change: f64 = 0.0;
        for k in 0..nz {
            for i in 0..N {
                y[k][i] += r[k][i];
                change = change.max((A[i] * r[k][i]).abs());
            }
        }
        if !change.is_finite() {
            return None;
        }
        if change <= 1e-12 {
            return Some((y, it));
        }
    }
    None
}

/// Burns and mixes `state` over `dt` (s) as one coupled system along the
/// structure path from `(lr0, lt0)` to `(lr1, lt1)`, with the mixing
/// coefficients of `coef_state` (`conv` settings).
///
/// # Errors
///
/// Returns [`EngineError`] when the profiles cannot be computed, a cell is
/// hotter than the network allows, or even the backward-Euler fallback
/// fails.
#[allow(clippy::too_many_arguments)]
pub fn coupled_step<P: MathPolicy>(
    state: &mut State,
    coef_state: &State,
    conv: Convection,
    lr0: &[f64],
    lt0: &[f64],
    lr1: &[f64],
    lt1: &[f64],
    dt: f64,
    sdirk2: bool,
    stats: &mut CoupleStats,
    work: &mut CostCounters,
) -> Result<(), EngineError> {
    let nz = state.n_zones();
    for k in 0..nz {
        if P::exp(lt0[k]).max(P::exp(lt1[k])) > T_MAX {
            return Err(EngineError::Micro(MicroError::OutOfDomain {
                provider: "toy-burn",
                zone: k,
            }));
        }
    }
    let prof = FaceProfile::<P>::of(coef_state, conv)?;
    work.record(WorkEvent::ProviderZones, 2 * nz as u64);
    let mut a = vec![0.0; nz + 1];
    for k in 1..nz {
        let r = P::exp(coef_state.ln_r[k]);
        let s = FOUR_PI * r * r * prof.rho_face[k];
        let dm_bar = 0.5 * (state.dm[k - 1] + state.dm[k]);
        a[k] = s * s * prof.d_mix[k] / dm_bar;
    }
    let y0: Vec<Vector> = (0..nz).map(|k| molar(&state.x, k)).collect();
    let path = |f: f64| -> (Vec<f64>, Vec<f64>) {
        (
            (0..nz).map(|k| lr0[k] + f * (lr1[k] - lr0[k])).collect(),
            (0..nz).map(|k| lt0[k] + f * (lt1[k] - lt0[k])).collect(),
        )
    };
    let fail = || EngineError::Component {
        component: "toy-coupled-burn-mix",
        message: "coupled backward Euler did not converge".to_owned(),
    };
    let ok = |y: &[Vector]| {
        y.iter()
            .all(|v| v.iter().zip(A).all(|(x, ai)| x * ai >= -1e-10))
    };
    let mut result: Option<Vec<Vector>> = None;
    if sdirk2 {
        let g = 1.0 - std::f64::consts::FRAC_1_SQRT_2;
        let (lra, lta) = path(g);
        if let Some((y1, n1)) =
            stage::<P>(&lra, &lta, &a, &state.dm, &y0, g * dt, &y0)
        {
            stats.iterations += n1;
            let c = (1.0 - g) / g;
            let b: Vec<Vector> = y0
                .iter()
                .zip(&y1)
                .map(|(p, q)| std::array::from_fn(|i| p[i] + c * (q[i] - p[i])))
                .collect();
            if let Some((y2, n2)) =
                stage::<P>(lr1, lt1, &a, &state.dm, &b, g * dt, &y1)
            {
                stats.iterations += n2;
                if ok(&y2) {
                    result = Some(y2);
                }
            }
        }
        if result.is_none() {
            stats.fallbacks += 1;
        }
    }
    let y = match result {
        Some(y) => y,
        None => {
            let (y, n) = stage::<P>(lr1, lt1, &a, &state.dm, &y0, dt, &y0)
                .ok_or_else(fail)?;
            stats.iterations += n;
            y
        }
    };
    work.record(WorkEvent::BurnSubsteps, 2 * nz as u64);
    for (k, yk) in y.iter().enumerate() {
        for i in 0..N {
            let mut v = A[i] * yk[i];
            if v < 0.0 {
                v = 0.0;
                stats.clips += 1;
            }
            state.x.set(i, k, v);
        }
    }
    Ok(())
}
