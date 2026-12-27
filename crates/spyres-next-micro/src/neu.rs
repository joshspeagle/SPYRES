// SPDX-License-Identifier: GPL-3.0-or-later
//! The frozen thermal-neutrino losses as an engine provider.

use spyres_neu::{neu_get, NeuFlags};
use spyres_next_engine::error::MicroError;
use spyres_next_engine::micro::{
    BatchKey, BatchOutput, NeuOut, Provider, ProviderKind, ThermoBatch,
};
use spyres_next_num::{CostCounters, Exact, MathPolicy, WorkEvent};

use crate::consts::LN10;

const NAME: &str = "oracle-neu (frozen spyres-neu)";

/// Below this temperature MESA sets the thermal-neutrino loss to zero
/// (`Tmin_neu`, `neu/public/neu_def.f90:24`, `star/private/micro.f90:221`).
pub const T_MIN_NEU: f64 = 1.0e7;

/// Frozen thermal-neutrino losses, every channel on.
#[derive(Debug, Clone, Copy)]
pub struct OracleNeu {
    /// MESA's `non_nuc_neu_factor` on the loss and its partials
    /// (`star/private/neu.f90:106`); at or below `0` the loss is `0`
    /// (`neu.f90:67`, `micro.f90:227`). `1` by default, which multiplies
    /// nothing.
    pub factor: f64,
}

impl Default for OracleNeu {
    fn default() -> Self {
        Self { factor: 1.0 }
    }
}

impl Provider<Exact> for OracleNeu {
    type Input = ThermoBatch;
    type Output = NeuOut;
    type Hints = ();

    fn name(&self) -> &'static str {
        NAME
    }

    fn kind(&self) -> ProviderKind {
        ProviderKind::Oracle
    }

    fn eval_batch(
        &self,
        _key: BatchKey,
        input: &ThermoBatch,
        out: &mut NeuOut,
        (): &mut (),
        work: &mut CostCounters,
    ) -> Result<(), MicroError> {
        let _timer = crate::timers::guard(crate::timers::Slot::Neu);
        input.check(NAME)?;
        let n = input.len();
        out.resize(n);
        let f = &mut out.eps_neu;
        let mut evaluated = 0_u64;
        for k in 0..n {
            let (lr, lt) = (input.ln_rho[k], input.ln_t[k]);
            if !(lr.is_finite() && lt.is_finite()) {
                return Err(MicroError::OutOfDomain {
                    provider: NAME,
                    zone: input.first_zone + k,
                });
            }
            let t = Exact::exp(lt);
            if t < T_MIN_NEU || self.factor <= 0.0 {
                f.val[k] = 0.0;
                f.d_ln_rho[k] = 0.0;
                f.d_ln_t[k] = 0.0;
                continue;
            }
            let rho = Exact::exp(lr);
            let r = neu_get(
                Some(t),
                Some(lt / LN10),
                Some(rho),
                Some(lr / LN10),
                input.abar[k],
                input.zbar[k],
                7.5,
                NeuFlags::all(),
            )
            .map_err(|e| MicroError::Oracle {
                provider: NAME,
                message: e.to_string(),
            })?;
            let (mut val, mut d_rho, mut d_t) =
                (r.total.val, r.total.d_rho, r.total.d_t);
            #[allow(clippy::float_cmp)] // MESA tests exactly 1
            if self.factor != 1.0 {
                val *= self.factor;
                d_rho *= self.factor;
                d_t *= self.factor;
            }
            f.val[k] = val;
            f.d_ln_rho[k] = d_rho * rho;
            f.d_ln_t[k] = d_t * t;
            evaluated += 1;
        }
        work.record(WorkEvent::ProviderZones, evaluated);
        crate::timers::count(crate::timers::Count::Neu, evaluated);
        Ok(())
    }
}
