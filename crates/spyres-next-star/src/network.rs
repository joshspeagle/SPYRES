// SPDX-License-Identifier: GPL-3.0-or-later
//! Backward-Euler burning of each zone with the compiled network (`#2228`).
//!
//! The network right-hand side `dY/dt(Y; rho, T)` and its Jacobian come
//! from [`CompiledNetwork::eval_zone`] (MESA `basic.net` rates from the
//! frozen tables, screening `chugunov` compiled per charge pair). This
//! module only integrates: `Y = Y_n + dt f(Y)` at fixed `ln rho`, `ln T`,
//! solved by Newton iteration from `Y_n`.

use std::sync::{Arc, Mutex};

use spyres_next_engine::burn::{BurnBatch, BurnIntegrator, BurnResult};
use spyres_next_engine::error::MicroError;
use spyres_next_engine::state::SpeciesMajor;
use spyres_next_net::provider::NetWorkspace as Workspace;
use spyres_next_net::provider::{CompiledNetwork, ZoneNet};
use spyres_next_num::{CostCounters, MathPolicy, WorkEvent};

use crate::dense::{lu_factor, lu_solve};
use crate::physics::abar_zbar;
use crate::species::{A, N_SPECIES};

const NAME: &str = "star-burn (compiled network, backward Euler)";

/// Result of burning one zone.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZoneBurn {
    /// Molar abundances at the end of the step (mol g^-1).
    pub y: [f64; N_SPECIES],
    /// Newton iterations taken.
    pub iterations: u32,
    /// `eps_nuc` at the end state (erg g^-1 s^-1).
    pub eps_end: f64,
}

/// Burns one zone for `dt` (s) with backward Euler at fixed `ln rho`,
/// `ln T`, to a mass-fraction correction of at most `1e-13`.
///
/// A correction that would make an abundance negative is shortened (a
/// line search towards the positive orthant), and a negative correction to
/// an abundance that is exactly zero is dropped. Converged abundances are
/// never clipped.
///
/// # Errors
///
/// [`MicroError::OutOfDomain`] when the iteration does not converge in 50
/// iterations, the line search stalls, or a final abundance is negative;
/// [`MicroError::Oracle`] when the network evaluation fails.
#[allow(clippy::too_many_arguments)]
pub fn burn_zone<P: MathPolicy>(
    net: &CompiledNetwork,
    ws: &mut Workspace,
    zn: &mut ZoneNet,
    ln_rho: f64,
    ln_t: f64,
    y0: &[f64; N_SPECIES],
    dt: f64,
    zone: usize,
) -> Result<ZoneBurn, MicroError> {
    const N: usize = N_SPECIES;
    let fail = MicroError::OutOfDomain {
        provider: NAME,
        zone,
    };
    let mut y = *y0;
    let mut piv = [0usize; N];
    let mut x = [0.0; N];
    let mut eval = |y: &[f64; N], zn: &mut ZoneNet| -> Result<(), MicroError> {
        let mut xs = SpeciesMajor::zeros(N, 1);
        for i in 0..N {
            x[i] = A[i] * y[i];
            xs.set(i, 0, x[i]);
        }
        let (abar, zbar) = abar_zbar(&xs, 0);
        net.eval_zone::<P>(ws, &x, ln_rho, ln_t, abar, zbar, zn)
            .map_err(|e| MicroError::Oracle {
                provider: NAME,
                message: e.0,
            })
    };
    for it in 1..=50 {
        eval(&y, zn)?;
        let mut m = [0.0; N * N];
        let mut g = [0.0; N];
        for i in 0..N {
            g[i] = -(y[i] - y0[i] - dt * zn.dydt[i]);
            for j in 0..N {
                m[j * N + i] = -dt * zn.jac[j * N + i];
            }
            m[i * N + i] += 1.0;
        }
        lu_factor(&mut m, N, &mut piv).map_err(|()| fail.clone())?;
        lu_solve(&m, N, &piv, &mut g);
        let mut lambda: f64 = 1.0;
        for i in 0..N {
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
        if change <= 1e-13 && lambda == 1.0 {
            if y.iter().any(|v| *v < 0.0) {
                return Err(fail);
            }
            eval(&y, zn)?;
            return Ok(ZoneBurn {
                y,
                iterations: it,
                eps_end: zn.eps_nuc,
            });
        }
    }
    Err(fail)
}

/// Backward-Euler burn integrator over a batch: each zone is burned at
/// the end-point `ln rho`, `ln T` of the batch, one substep per zone.
#[derive(Debug)]
pub struct NetBurn {
    net: Arc<CompiledNetwork>,
    ws: Mutex<Option<(Workspace, ZoneNet)>>,
}

impl Clone for NetBurn {
    fn clone(&self) -> Self {
        Self::new(Arc::clone(&self.net))
    }
}

impl NetBurn {
    /// A burn integrator over `net`.
    #[must_use]
    pub fn new(net: Arc<CompiledNetwork>) -> Self {
        Self {
            net,
            ws: Mutex::new(None),
        }
    }
}

impl<P: MathPolicy> BurnIntegrator<P> for NetBurn {
    fn burn(
        &self,
        batch: &BurnBatch,
        out: &mut BurnResult,
        work: &mut CostCounters,
    ) -> Result<(), MicroError> {
        let b = &batch.start;
        b.check(NAME)?;
        if batch.sensitivities {
            return Err(MicroError::Unsupported {
                provider: NAME,
                what: "burn sensitivities",
            });
        }
        let n = b.len();
        if batch.ln_rho_end.len() != n || batch.ln_t_end.len() != n {
            return Err(MicroError::Shape { provider: NAME });
        }
        let mut guard = self.ws.lock().map_err(|_| MicroError::Oracle {
            provider: NAME,
            message: "poisoned workspace".into(),
        })?;
        let (ws, zn) = guard
            .get_or_insert_with(|| (self.net.workspace(), ZoneNet::default()));
        out.x_end = SpeciesMajor::zeros(N_SPECIES, n);
        out.eps_mean.resize(n, 0.0);
        out.d_eps_mean.clear();
        out.substeps.resize(n, 0);
        let mut its = 0_u64;
        for k in 0..n {
            let mut y0 = [0.0; N_SPECIES];
            for (i, v) in y0.iter_mut().enumerate() {
                *v = b.x.get(i, k) / A[i];
            }
            let zone = b.first_zone + k;
            let (lr, lt) = (batch.ln_rho_end[k], batch.ln_t_end[k]);
            let res =
                burn_zone::<P>(&self.net, ws, zn, lr, lt, &y0, batch.dt, zone)?;
            for i in 0..N_SPECIES {
                out.x_end.set(i, k, A[i] * res.y[i]);
            }
            out.eps_mean[k] = res.eps_end;
            out.substeps[k] = 1;
            its += u64::from(res.iterations);
        }
        work.record(WorkEvent::BurnSubsteps, its);
        Ok(())
    }
}
