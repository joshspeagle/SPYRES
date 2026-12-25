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

/// One implicit stage `y - gh f(y) = b`, with the burning rates of cell
/// `k` given by `rates(k, y_k) = (dy/dt, column-major Jacobian)`, from
/// `guess`. Returns the solution and the Newton iteration count.
fn stage<F>(
    rates: F,
    a: &[f64],
    dm: &[f64],
    b: &[Vector],
    gh: f64,
    guess: &[Vector],
) -> Option<(Vec<Vector>, u64)>
where
    F: Fn(usize, &Vector) -> (Vector, Block),
{
    let nz = dm.len();
    let mut y = guess.to_vec();
    let lo: Vec<f64> = (0..nz).map(|k| gh * a[k] / dm[k]).collect();
    let up: Vec<f64> = (0..nz).map(|k| gh * a[k + 1] / dm[k]).collect();
    let one = WARM_ON.with(std::cell::Cell::get)
        && std::env::var("PTIME_PASS2_ONE").is_ok();
    for it in 1..=25u64 {
        let mut d = Vec::with_capacity(nz);
        let mut r = Vec::with_capacity(nz);
        for k in 0..nz {
            let (f, jac) = rates(k, &y[k]);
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
        if change <= 1e-12 || one {
            return Some((y, it));
        }
    }
    None
}

thread_local! {
    /// Probe (`#2226`): stage solutions of the last SDIRK2 call, used as
    /// Newton starting points when [`WARM_ON`] is set (second pass).
    static WARM: std::cell::RefCell<Option<(Vec<Vector>, Vec<Vector>)>> =
        const { std::cell::RefCell::new(None) };
    /// Probe (`#2226`): start the next SDIRK2 stages from [`WARM`].
    pub static WARM_ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// SDIRK2 (`gamma = 1 - 1/sqrt 2`) over `dt` of the coupled system with
/// rates `rates(s, k, y_k)` at path fraction `s` of the step. Returns the
/// end state and the Newton iterations, or `None` when a stage fails.
fn sdirk2<F>(
    rates: F,
    a: &[f64],
    dm: &[f64],
    y0: &[Vector],
    dt: f64,
) -> Option<(Vec<Vector>, u64)>
where
    F: Fn(f64, usize, &Vector) -> (Vector, Block),
{
    let g = 1.0 - std::f64::consts::FRAC_1_SQRT_2;
    let warm = WARM.with(|w| {
        if WARM_ON.with(std::cell::Cell::get) {
            w.borrow().clone().filter(|(s1, _)| s1.len() == y0.len())
        } else {
            None
        }
    });
    let (g1, g2) = match &warm {
        Some((s1, s2)) => (s1.as_slice(), Some(s2.as_slice())),
        None => (y0, None),
    };
    let (y1, n1) = stage(|k, y| rates(g, k, y), a, dm, y0, g * dt, g1)?;
    let c = (1.0 - g) / g;
    let b: Vec<Vector> = y0
        .iter()
        .zip(&y1)
        .map(|(p, q)| std::array::from_fn(|i| p[i] + c * (q[i] - p[i])))
        .collect();
    let (y2, n2) = stage(
        |k, y| rates(1.0, k, y),
        a,
        dm,
        &b,
        g * dt,
        g2.unwrap_or(&y1),
    )?;
    WARM.with(|w| *w.borrow_mut() = Some((y1, y2.clone())));
    Some((y2, n1 + n2))
}

/// Backward Euler over `dt` of the coupled system (rates at the step end).
fn backward_euler<F>(
    rates: F,
    a: &[f64],
    dm: &[f64],
    y0: &[Vector],
    dt: f64,
) -> Option<(Vec<Vector>, u64)>
where
    F: Fn(f64, usize, &Vector) -> (Vector, Block),
{
    stage(|k, y| rates(1.0, k, y), a, dm, y0, dt, y0)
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
    use_sdirk2: bool,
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
    let rates = |f: f64, k: usize, y: &Vector| {
        rhs_and_jacobian::<P>(
            lr0[k] + f * (lr1[k] - lr0[k]),
            lt0[k] + f * (lt1[k] - lt0[k]),
            y,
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
    if use_sdirk2 {
        match sdirk2(rates, &a, &state.dm, &y0, dt) {
            Some((y, n)) => {
                stats.iterations += n;
                if ok(&y) {
                    result = Some(y);
                }
            }
            None => {}
        }
        if result.is_none() {
            stats.fallbacks += 1;
        }
    }
    let y = match result {
        Some(y) => y,
        None => {
            let (y, n) = backward_euler(rates, &a, &state.dm, &y0, dt)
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A linear network: species 0 decays into species 1 at rate `k`
    /// (s^-1), conserving mass (`A[0] y0 + A[1] y1` for the toy masses is
    /// not conserved, so the test checks molar sums of this pair only).
    fn decay(k: f64) -> impl Fn(f64, usize, &Vector) -> (Vector, Block) {
        move |_, _, y: &Vector| {
            let mut f = [0.0; N];
            let mut jac = [0.0; N * N];
            f[0] = -k * y[0];
            f[1] = k * y[0];
            jac[0] = -k; // d f0 / d y0 (column 0, row 0)
            jac[1] = k; // d f1 / d y0 (column 0, row 1)
            (f, jac)
        }
    }

    fn no_burn() -> impl Fn(f64, usize, &Vector) -> (Vector, Block) {
        |_, _, _: &Vector| ([0.0; N], [0.0; N * N])
    }

    /// SDIRK2 amplification factor for `y' = lambda y`, `z = lambda h`.
    fn r_sdirk2(z: f64) -> f64 {
        let g = 1.0 - std::f64::consts::FRAC_1_SQRT_2;
        let y1 = 1.0 / (1.0 - g * z);
        (1.0 + (1.0 - g) / g * (y1 - 1.0)) / (1.0 - g * z)
    }

    fn state(nz: usize, f: impl Fn(usize, usize) -> f64) -> Vec<Vector> {
        (0..nz).map(|k| std::array::from_fn(|i| f(k, i))).collect()
    }

    #[test]
    fn linear_decay_without_mixing_matches_the_exact_sdirk2_and_be_factors() {
        let (k, dt) = (3.0e-3, 700.0);
        let y0 =
            state(3, |c, i| if i == 0 { 0.1 * (c + 1) as f64 } else { 0.0 });
        let (a, dm) = (vec![0.0; 4], vec![1.0, 2.0, 3.0]);
        let (y, _) = sdirk2(decay(k), &a, &dm, &y0, dt).unwrap();
        let (yb, _) = backward_euler(decay(k), &a, &dm, &y0, dt).unwrap();
        for c in 0..3 {
            let e = y0[c][0] * r_sdirk2(-k * dt);
            assert!((y[c][0] - e).abs() <= 1e-14 * y0[c][0], "cell {c}");
            assert!((y[c][0] + y[c][1] - y0[c][0]).abs() <= 1e-15);
            let eb = y0[c][0] / (1.0 + k * dt);
            assert!((yb[c][0] - eb).abs() <= 1e-14 * y0[c][0], "cell {c}");
        }
    }

    #[test]
    fn a_uniform_state_with_core_sized_mixing_coefficients_burns_as_one_cell() {
        // Mixing leaves a uniform state alone, so with coefficients of
        // order 1e27 the result must equal the one-cell factor exactly
        // (the excess-form elimination keeps the burning blocks).
        let (k, dt, nz) = (2.0e-2, 150.0, 40);
        let y0 = state(nz, |_, i| [0.6, 0.1, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0][i]);
        let dm: Vec<f64> =
            (0..nz).map(|c| 1e30 * (1.0 + 0.1 * c as f64)).collect();
        let mut a = vec![1e27 * 1e30; nz + 1];
        a[0] = 0.0;
        a[nz] = 0.0;
        let (y, _) = sdirk2(decay(k), &a, &dm, &y0, dt).unwrap();
        let e = 0.6 * r_sdirk2(-k * dt);
        for c in 0..nz {
            assert!(
                (y[c][0] - e).abs() <= 1e-13,
                "cell {c}: {} vs {e}",
                y[c][0]
            );
            assert!((y[c][2] - 0.05).abs() <= 1e-15, "untouched species");
        }
    }

    #[test]
    fn mixing_alone_conserves_every_species_and_strong_mixing_reaches_the_mass_weighted_mean(
    ) {
        let nz = 25;
        let y0 =
            state(nz, |c, i| 0.01 + 0.5 * ((c * 7 + i * 3) % 11) as f64 / 11.0);
        let dm: Vec<f64> = (0..nz).map(|c| 1.0 + (c % 4) as f64).collect();
        for (scale, strong) in [(1e-3, false), (1.0, false), (1e20, true)] {
            let mut a: Vec<f64> =
                (0..=nz).map(|f| scale * (1.0 + (f % 3) as f64)).collect();
            a[0] = 0.0;
            a[nz] = 0.0;
            for be in [false, true] {
                let (y, _) = if be {
                    backward_euler(no_burn(), &a, &dm, &y0, 10.0).unwrap()
                } else {
                    sdirk2(no_burn(), &a, &dm, &y0, 10.0).unwrap()
                };
                for i in 0..N {
                    let m0: f64 = (0..nz).map(|c| dm[c] * y0[c][i]).sum();
                    let m1: f64 = (0..nz).map(|c| dm[c] * y[c][i]).sum();
                    assert!(
                        (m1 - m0).abs() <= 1e-13 * m0,
                        "species {i} scale {scale}"
                    );
                    if strong {
                        let mean = m0 / dm.iter().sum::<f64>();
                        for c in 0..nz {
                            assert!(
                                (y[c][i] - mean).abs() <= 1e-12,
                                "cell {c}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn two_cell_mixing_decays_the_difference_by_the_exact_amplification_factor()
    {
        // dm = 1 each, coefficient a: the difference d = y0 - y1 obeys
        // d' = -2 a d, the sum is constant.
        let (a_mix, dt) = (0.37, 1.9);
        let y0 = state(2, |c, i| if i == 0 { [0.8, 0.2][c] } else { 0.0 });
        let a = vec![0.0, a_mix, 0.0];
        let dm = vec![1.0, 1.0];
        let z = -2.0 * a_mix * dt;
        let (y, _) = sdirk2(no_burn(), &a, &dm, &y0, dt).unwrap();
        let (yb, _) = backward_euler(no_burn(), &a, &dm, &y0, dt).unwrap();
        let d0 = 0.6;
        assert!(((y[0][0] - y[1][0]) - d0 * r_sdirk2(z)).abs() <= 1e-14);
        assert!(((yb[0][0] - yb[1][0]) - d0 / (1.0 - z)).abs() <= 1e-14);
        assert!((y[0][0] + y[1][0] - 1.0).abs() <= 1e-15);
    }

    #[test]
    fn the_block_solver_matches_a_dense_solve_of_the_same_system() {
        let nz = 5;
        let n = nz * N;
        let d: Vec<Block> = (0..nz)
            .map(|c| {
                std::array::from_fn(|e| {
                    let (i, j) = (e % N, e / N);
                    if i == j {
                        2.0 + c as f64
                    } else {
                        0.1 * ((i + 2 * j + c) % 5) as f64 - 0.2
                    }
                })
            })
            .collect();
        let lo = vec![0.0, 0.5, 1.5, 0.25, 3.0];
        let up = vec![0.7, 0.2, 1.1, 0.4, 0.0];
        let r0: Vec<Vector> = state(nz, |c, i| (c * N + i) as f64 * 0.01 - 0.1);
        let mut dense = vec![0.0; n * n];
        for c in 0..nz {
            for i in 0..N {
                let row = c * N + i;
                for j in 0..N {
                    dense[(c * N + j) * n + row] = d[c][j * N + i];
                }
                dense[row * n + row] += lo[c] + up[c];
                if c > 0 {
                    dense[((c - 1) * N + i) * n + row] = -lo[c];
                }
                if c + 1 < nz {
                    dense[((c + 1) * N + i) * n + row] = -up[c];
                }
            }
        }
        let mut piv = vec![0usize; n];
        lu_factor(&mut dense, n, &mut piv).unwrap();
        let mut x: Vec<f64> = r0.iter().flatten().copied().collect();
        lu_solve(&dense, n, &piv, &mut x);
        let mut r = r0.clone();
        block_thomas(&d, &lo, &up, &mut r).unwrap();
        for c in 0..nz {
            for i in 0..N {
                assert!((r[c][i] - x[c * N + i]).abs() <= 1e-13, "({c},{i})");
            }
        }
    }
}
