// SPDX-License-Identifier: GPL-3.0-or-later
//! Toy nuclear network: analytic pp-chain, CNO-cycle, triple-alpha and
//! alpha-capture rates on eight species, with a backward-Euler burn
//! integrator.
//!
//! Molar rates `r_j` (mol g^-1 s^-1) of nine reactions, with
//! `T9 = T / 10^9 K`, `T8 = T / 10^8 K` and molar abundances `Y_i`:
//!
//! | `j` | reaction | rate | `Q` (`MeV`) |
//! | :-- | :-- | :-- | :-- |
//! | 0 | `3 h1 -> he3` (pp) | `A_pp rho Y_h^2 T9^-2/3 exp(-3.381 T9^-1/3) g11` | 6.671 |
//! | 1 | `2 he3 -> he4 + 2 h1` | `rho Y_he3^2 / 2 * 6.04e10 T9^-2/3 exp(-12.276 T9^-1/3)` | 12.860 |
//! | 2 | `4 h1 -> he4` (CNO cycle) | `nu Y_cno`, `nu = A_cno rho Y_h T9^-2/3 exp(-15.231 T9^-1/3 - (T9/0.8)^2) g14` | 25.0 |
//! | 3 | `c12 + 2 h1 -> n14` | `50 nu Y_c12` | 11.0 |
//! | 4 | `o16 + 2 h1 -> n14 + he4` | `0.5 nu Y_o16` | 4.0 |
//! | 5 | `3 he4 -> c12` | `A_3a rho^2 Y_he4^3 T8^-3 exp(-44.027 / T8)` | 7.275 |
//! | 6 | `c12 + he4 -> o16` | `rho Y_c12 Y_he4 * 1.04e8 T9^-2 exp(-32.12 T9^-1/3)` | 7.162 |
//! | 7 | `o16 + he4 -> ne20` | `rho Y_o16 Y_he4 * 1.0e9 T9^-2/3 exp(-39.76 T9^-1/3)` | 4.730 |
//! | 8 | `ne20 + he4 -> mg24` | `rho Y_ne20 Y_he4 * 4.1e9 T9^-2/3 exp(-46.77 T9^-1/3)` | 9.316 |
//!
//! with `g11 = 1 + 3.82 T9 + 1.51 T9^2 + 0.144 T9^3 - 0.0114 T9^4`,
//! `g14 = 1 - 2.00 T9 + 3.41 T9^2 - 2.43 T9^3` and `Y_cno = Y_c12 + Y_n14 +
//! Y_o16`. The pp, CNO and triple-alpha prefactors `A_pp`, `A_cno`, `A_3a`
//! convert the familiar textbook energy-generation fits
//! (`eps_pp = 2.57e4 ...`, `eps_CNO = 8.24e25 ...`, `eps_3a = 5.09e11 ...`)
//! into molar rates with the `Q` values above (the pp fit is the
//! equilibrium chain, which releases `6.671 + 12.860 / 2 = 13.101` `MeV` per
//! `3 h1 -> he3`). Every reaction conserves `sum_i A_i Y_i` exactly with
//! integer mass numbers. There is no screening and the `Q` values already
//! exclude neutrino losses. The rates are toy rates: they have the right
//! form and magnitude but are not a nuclear-physics reference, and `g14`
//! makes the CNO rate unphysical above `T9 = 0.5`, so the provider refuses
//! zones hotter than [`T_MAX`].

use spyres_next_engine::burn::{BurnBatch, BurnIntegrator, BurnResult};
use spyres_next_engine::error::MicroError;
use spyres_next_engine::micro::{
    BatchKey, BatchOutput, NetOut, Provider, ProviderKind, ThermoBatch,
};
use spyres_next_engine::state::SpeciesMajor;
use spyres_next_num::{CostCounters, MathPolicy, Real, WorkEvent};

use crate::consts::MEV_PER_MOL;
use crate::dense::{lu_factor, lu_solve};
use crate::dual::Dual;
use crate::eos::check_zone;
use crate::species::{A, C12, H1, HE3, HE4, N14, NE20, N_SPECIES, O16};

/// Number of reactions.
pub const N_REACTIONS: usize = 9;

/// Energy released per reaction (`MeV`), neutrino losses excluded.
pub const Q_MEV: [f64; N_REACTIONS] =
    [6.671, 12.860, 25.0, 11.0, 4.0, 7.275, 7.162, 4.730, 9.316];

/// Highest temperature the toy rates are used at (K).
pub const T_MAX: f64 = 5.0e8;

/// Change of molar abundance per reaction: `NU[j][i]` is the number of
/// nuclei of species `i` made (positive) or used (negative) by reaction
/// `j`.
pub const NU: [[f64; N_SPECIES]; N_REACTIONS] = [
    [-3.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [2.0, -2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [-4.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [-2.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0],
    [-2.0, 0.0, 1.0, 0.0, 1.0, -1.0, 0.0, 0.0],
    [0.0, 0.0, -3.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, -1.0, 0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, 0.0, 0.0, -1.0, 1.0, 0.0],
    [0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0, 1.0],
];

const A_PP: f64 = 2.57e4 / (13.101 * MEV_PER_MOL);
const A_CNO: f64 = 8.24e25 * 14.0 / (25.0 * MEV_PER_MOL);
const A_3A: f64 = 5.09e11 * 64.0 / (7.275 * MEV_PER_MOL);

/// Molar rates (mol g^-1 s^-1) of the nine reactions at `ln rho`
/// (ln g cm^-3), `ln T` (ln K) and molar abundances `y` (mol g^-1).
#[must_use]
pub fn rates<R: Real>(
    ln_rho: R,
    ln_t: R,
    y: &[R; N_SPECIES],
) -> [R; N_REACTIONS] {
    let c = R::cst;
    let rho = ln_rho.exp();
    let ln_t9 = ln_t - c(1e9).ln();
    let t9 = ln_t9.exp();
    let t9m13 = (c(-1.0 / 3.0) * ln_t9).exp();
    let t9m23 = t9m13 * t9m13;
    let t9_2 = t9 * t9;
    let g11 = c(1.0) + c(3.82) * t9 + c(1.51) * t9_2 + c(0.144) * t9_2 * t9
        - c(0.0114) * t9_2 * t9_2;
    let g14 = c(1.0) - c(2.0) * t9 + c(3.41) * t9_2 - c(2.43) * t9_2 * t9;
    let pp = c(A_PP) * rho * t9m23 * (c(-3.381) * t9m13).exp() * g11;
    let l33 = c(6.04e10) * t9m23 * (c(-12.276) * t9m13).exp();
    let x08 = t9 / c(0.8);
    let nu = c(A_CNO)
        * rho
        * y[H1]
        * t9m23
        * (c(-15.231) * t9m13 - x08 * x08).exp()
        * g14;
    let inv_t8 = (c(1e8).ln() - ln_t).exp();
    let tri = c(A_3A)
        * rho
        * rho
        * inv_t8
        * inv_t8
        * inv_t8
        * (c(-44.027) * inv_t8).exp();
    let l7 = c(1.04e8) / t9_2 * (c(-32.12) * t9m13).exp();
    let l8 = c(1.0e9) * t9m23 * (c(-39.76) * t9m13).exp();
    let l9 = c(4.1e9) * t9m23 * (c(-46.77) * t9m13).exp();
    let y_cno = y[C12] + y[N14] + y[O16];
    let he = y[HE4];
    [
        pp * y[H1] * y[H1],
        c(0.5) * rho * y[HE3] * y[HE3] * l33,
        nu * y_cno,
        c(50.0) * nu * y[C12],
        c(0.5) * nu * y[O16],
        tri * he * he * he,
        rho * y[C12] * he * l7,
        rho * y[O16] * he * l8,
        rho * y[NE20] * he * l9,
    ]
}

/// Molar abundance rates `dY_i/dt` (mol g^-1 s^-1) from reaction rates.
#[must_use]
pub fn dydt<R: Real>(r: &[R; N_REACTIONS]) -> [R; N_SPECIES] {
    let mut out = [R::cst(0.0); N_SPECIES];
    for (j, rj) in r.iter().enumerate() {
        for (i, o) in out.iter_mut().enumerate() {
            let nu = NU[j][i];
            if nu != 0.0 {
                *o = *o + R::cst(nu) * *rj;
            }
        }
    }
    out
}

/// Specific nuclear energy generation (erg g^-1 s^-1) from reaction rates.
#[must_use]
pub fn eps_nuc<R: Real>(r: &[R; N_REACTIONS]) -> R {
    let mut e = R::cst(0.0);
    for (j, rj) in r.iter().enumerate() {
        e = e + R::cst(Q_MEV[j] * MEV_PER_MOL) * *rj;
    }
    e
}

/// Molar abundances of zone `k` of a species-major composition.
pub(crate) fn molar(x: &SpeciesMajor, k: usize) -> [f64; N_SPECIES] {
    let mut y = [0.0; N_SPECIES];
    for (i, yi) in y.iter_mut().enumerate() {
        *yi = x.get(i, k) / A[i];
    }
    y
}

fn check_temperature<P: MathPolicy>(
    b: &ThermoBatch,
    k: usize,
    provider: &'static str,
) -> Result<(), MicroError> {
    check_zone(b, k, provider)?;
    if b.ln_t[k] > P::ln(T_MAX) {
        return Err(MicroError::OutOfDomain {
            provider,
            zone: b.first_zone + k,
        });
    }
    Ok(())
}

/// The toy network as an engine provider
/// ([`spyres_next_engine::micro::Network`]).
///
/// Fills `eps_nuc` with exact partials in `ln rho` and `ln T` at fixed
/// composition, `dydt` and the exact Jacobian `d(dY_i/dt)/dY_j`.
#[derive(Debug, Clone, Copy, Default)]
pub struct ToyNetwork;

impl<P: MathPolicy> Provider<P> for ToyNetwork {
    type Input = ThermoBatch;
    type Output = NetOut;
    type Hints = ();

    fn name(&self) -> &'static str {
        "toy-network"
    }

    fn kind(&self) -> ProviderKind {
        ProviderKind::Native
    }

    fn eval_batch(
        &self,
        _key: BatchKey,
        input: &ThermoBatch,
        out: &mut NetOut,
        (): &mut (),
        work: &mut CostCounters,
    ) -> Result<(), MicroError> {
        input.check("toy-network")?;
        if input.x.n_species() != N_SPECIES {
            return Err(MicroError::Shape {
                provider: "toy-network",
            });
        }
        let n = input.len();
        out.n_species = N_SPECIES;
        out.resize(n);
        for k in 0..n {
            check_temperature::<P>(input, k, "toy-network")?;
            let y = molar(&input.x, k);
            // eps and its partials in (ln rho, ln T) at fixed Y.
            let yd = y.map(Dual::<P, 2>::cst);
            let r = rates(
                Dual::<P, 2>::var(input.ln_rho[k], 0),
                Dual::var(input.ln_t[k], 1),
                &yd,
            );
            let e = eps_nuc(&r);
            out.eps_nuc.val[k] = e.v;
            out.eps_nuc.d_ln_rho[k] = e.d[0];
            out.eps_nuc.d_ln_t[k] = e.d[1];
            // dY/dt and its Jacobian in Y.
            let (f, jac) =
                rhs_and_jacobian::<P>(input.ln_rho[k], input.ln_t[k], &y);
            for i in 0..N_SPECIES {
                out.dydt[i * n + k] = f[i];
            }
            out.jac[k * N_SPECIES * N_SPECIES..(k + 1) * N_SPECIES * N_SPECIES]
                .copy_from_slice(&jac);
        }
        work.record(WorkEvent::ProviderZones, n as u64);
        Ok(())
    }
}

/// `dY/dt` (mol g^-1 s^-1) and the column-major Jacobian
/// `d(dY_i/dt)/dY_j` (s^-1) at one zone.
#[must_use]
pub fn rhs_and_jacobian<P: MathPolicy>(
    ln_rho: f64,
    ln_t: f64,
    y: &[f64; N_SPECIES],
) -> ([f64; N_SPECIES], [f64; N_SPECIES * N_SPECIES]) {
    let mut yd = [Dual::<P, N_SPECIES>::cst(0.0); N_SPECIES];
    for (i, v) in yd.iter_mut().enumerate() {
        *v = Dual::var(y[i], i);
    }
    let f = dydt(&rates(
        Dual::<P, N_SPECIES>::cst(ln_rho),
        Dual::cst(ln_t),
        &yd,
    ));
    let mut val = [0.0; N_SPECIES];
    let mut jac = [0.0; N_SPECIES * N_SPECIES];
    for i in 0..N_SPECIES {
        val[i] = f[i].v;
        for j in 0..N_SPECIES {
            jac[j * N_SPECIES + i] = f[i].d[j];
        }
    }
    (val, jac)
}

/// Result of one zone's backward-Euler burn.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZoneBurn {
    /// Molar abundances at the end of the step (mol g^-1).
    pub y: [f64; N_SPECIES],
    /// Newton iterations taken.
    pub iterations: u32,
}

/// Burns one zone for `dt` (s) with backward Euler at fixed `ln rho`,
/// `ln T`: solves `Y = Y_n + dt f(Y)` by Newton iteration from `Y_n`, to a
/// mass-fraction correction of at most `1e-13`.
///
/// A step that would make an abundance negative is shortened (a line
/// search towards the positive orthant), and a negative correction to an
/// abundance that is exactly zero is dropped (every rate destroying a
/// species is proportional to its abundance, so such a correction is
/// rounding); the converged abundances are never clipped.
///
/// # Errors
///
/// Returns [`MicroError::OutOfDomain`] naming `zone` when the iteration
/// does not converge in 50 iterations, the line search stalls, or a final
/// abundance is negative.
pub fn burn_zone<P: MathPolicy>(
    ln_rho: f64,
    ln_t: f64,
    y0: &[f64; N_SPECIES],
    dt: f64,
    zone: usize,
) -> Result<ZoneBurn, MicroError> {
    const N: usize = N_SPECIES;
    let fail = MicroError::OutOfDomain {
        provider: "toy-burn",
        zone,
    };
    let mut y = *y0;
    let mut piv = [0usize; N];
    for it in 1..=50 {
        let (f, jac) = rhs_and_jacobian::<P>(ln_rho, ln_t, &y);
        let mut m = [0.0; N * N];
        let mut g = [0.0; N];
        for i in 0..N {
            g[i] = -(y[i] - y0[i] - dt * f[i]);
            for j in 0..N {
                m[j * N + i] = -dt * jac[j * N + i];
            }
            m[i * N + i] += 1.0;
        }
        lu_factor(&mut m, N, &mut piv).map_err(|()| fail.clone())?;
        lu_solve(&m, N, &piv, &mut g);
        let mut lambda: f64 = 1.0;
        for i in 0..N {
            // Every rate that destroys species i is proportional to Y_i,
            // so at Y_i = 0 its rate is non-negative and a negative
            // correction is rounding in the solve.
            if y[i] == 0.0 && g[i] < 0.0 {
                g[i] = 0.0;
            }
            if y[i] + g[i] < 0.0 {
                lambda = lambda.min(0.9 * y[i] / -g[i]);
            }
        }
        if !(lambda.is_finite() && lambda > 1e-12) {
            return Err(fail);
        }
        let mut change: f64 = 0.0;
        for i in 0..N {
            let d = lambda * g[i];
            y[i] += d;
            change = change.max((A[i] * d).abs());
        }
        if !change.is_finite() {
            return Err(fail);
        }
        #[allow(clippy::float_cmp)]
        // `lambda` is set to exactly 1.0 for a full step
        if change <= 1e-13 && lambda == 1.0 {
            if y.iter().any(|v| *v < 0.0) {
                return Err(fail);
            }
            return Ok(ZoneBurn { y, iterations: it });
        }
    }
    Err(fail)
}

/// Backward-Euler burn integrator over a batch (the shared
/// [`BurnIntegrator`] of the split burn arm).
///
/// Each zone is burned at the end-point `ln rho`, `ln T` of the batch
/// (backward Euler); one substep per zone. Sensitivities are not
/// implemented and are refused.
#[derive(Debug, Clone, Copy, Default)]
pub struct BackwardEulerBurn;

impl<P: MathPolicy> BurnIntegrator<P> for BackwardEulerBurn {
    fn burn(
        &self,
        batch: &BurnBatch,
        out: &mut BurnResult,
        work: &mut CostCounters,
    ) -> Result<(), MicroError> {
        let b = &batch.start;
        b.check("toy-burn")?;
        if batch.sensitivities {
            return Err(MicroError::Unsupported {
                provider: "toy-burn",
                what: "burn sensitivities",
            });
        }
        let n = b.len();
        if batch.ln_rho_end.len() != n || batch.ln_t_end.len() != n {
            return Err(MicroError::Shape {
                provider: "toy-burn",
            });
        }
        out.x_end = SpeciesMajor::zeros(N_SPECIES, n);
        out.eps_mean.resize(n, 0.0);
        out.d_eps_mean.clear();
        out.substeps.resize(n, 0);
        for k in 0..n {
            check_temperature::<P>(b, k, "toy-burn")?;
            let y0 = molar(&b.x, k);
            let zone = b.first_zone + k;
            let (lr, lt) = (batch.ln_rho_end[k], batch.ln_t_end[k]);
            let res = burn_zone::<P>(lr, lt, &y0, batch.dt, zone)?;
            for i in 0..N_SPECIES {
                out.x_end.set(i, k, A[i] * res.y[i]);
            }
            let yd = res.y.map(Dual::<P, 1>::cst);
            out.eps_mean[k] =
                eps_nuc(&rates(Dual::<P, 1>::cst(lr), Dual::cst(lt), &yd)).v;
            out.substeps[k] = 1;
        }
        work.record(WorkEvent::BurnSubsteps, n as u64);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{A, NU};

    #[test]
    fn every_reaction_conserves_nucleon_number_exactly() {
        for nu in NU {
            let s: f64 = nu.iter().zip(A).map(|(n, a)| n * a).sum();
            assert_eq!(s, 0.0);
        }
    }
}
