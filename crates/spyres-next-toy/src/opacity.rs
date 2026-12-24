// SPDX-License-Identifier: GPL-3.0-or-later
//! Toy opacity: Kramers bound-free and free-free absorption plus electron
//! scattering.
//!
//! `kappa = (K_bf Z + K_ff (1 - Z)) (1 + X) rho T^-3.5 + 0.2 (1 + X)`
//! (cm^2 g^-1), with `X` the hydrogen and `Z` the metal mass fraction,
//! `K_bf = 4.34e24` (the textbook `4.34e25` divided by a guillotine factor
//! of 10) and `K_ff = 3.68e22`. These are toy constants of the familiar
//! Kramers form, not a fit to tabulated opacities: the toy star has no
//! hydrogen-ion or molecular opacity, so its envelope and effective
//! temperature differ from a real star's.

use spyres_next_engine::error::MicroError;
use spyres_next_engine::micro::{
    BatchKey, BatchOutput, KapOut, Provider, ProviderKind, ThermoBatch,
};
use spyres_next_num::{CostCounters, MathPolicy, Real, WorkEvent};

use crate::dual::Dual;
use crate::eos::check_zone;
use crate::species::{C12, H1, MG24, N14, NE20, O16};

/// Bound-free Kramers coefficient (cgs).
pub const K_BF: f64 = 4.34e24;
/// Free-free Kramers coefficient (cgs).
pub const K_FF: f64 = 3.68e22;
/// Electron-scattering opacity of pure hydrogen, divided by `1 + X`
/// (cm^2 g^-1).
pub const K_ES: f64 = 0.2;

/// Rosseland-mean toy opacity (cm^2 g^-1) at `ln rho` (ln g cm^-3) and
/// `ln T` (ln K), for hydrogen mass fraction `x_h` and metal mass fraction
/// `z`.
#[must_use]
pub fn kap<R: Real>(ln_rho: R, ln_t: R, x_h: f64, z: f64) -> R {
    let c = R::cst;
    let kramers = (ln_rho - c(3.5) * ln_t).exp();
    c((K_BF * z + K_FF * (1.0 - z)) * (1.0 + x_h)) * kramers
        + c(K_ES * (1.0 + x_h))
}

/// Hydrogen and metal mass fractions of zone `k` of a batch.
pub(crate) fn x_and_z(b: &ThermoBatch, k: usize) -> (f64, f64) {
    let z = [C12, N14, O16, NE20, MG24]
        .iter()
        .map(|&s| b.x.get(s, k))
        .sum();
    (b.x.get(H1, k), z)
}

/// The toy opacity as an engine provider
/// ([`spyres_next_engine::micro::Opacity`]), with exact partials in
/// `ln rho` and `ln T`.
#[derive(Debug, Clone, Copy, Default)]
pub struct ToyOpacity;

impl<P: MathPolicy> Provider<P> for ToyOpacity {
    type Input = ThermoBatch;
    type Output = KapOut;
    type Hints = ();

    fn name(&self) -> &'static str {
        "toy-opacity"
    }

    fn kind(&self) -> ProviderKind {
        ProviderKind::Native
    }

    fn eval_batch(
        &self,
        _key: BatchKey,
        input: &ThermoBatch,
        out: &mut KapOut,
        (): &mut (),
        work: &mut CostCounters,
    ) -> Result<(), MicroError> {
        input.check("toy-opacity")?;
        let n = input.len();
        out.resize(n);
        for k in 0..n {
            check_zone(input, k, "toy-opacity")?;
            let (x_h, z) = x_and_z(input, k);
            let v = kap(
                Dual::<P, 2>::var(input.ln_rho[k], 0),
                Dual::var(input.ln_t[k], 1),
                x_h,
                z,
            );
            out.kap.val[k] = v.v;
            out.kap.d_ln_rho[k] = v.d[0];
            out.kap.d_ln_t[k] = v.d[1];
        }
        work.record(WorkEvent::ProviderZones, n as u64);
        Ok(())
    }
}
