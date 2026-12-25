// SPDX-License-Identifier: GPL-3.0-or-later
//! The frozen Rosseland-mean opacity (radiative tables plus conduction) as
//! an engine provider.

use spyres_eos::{I_ETA, I_LN_FREE_E};
use std::sync::Arc;

use spyres_kap::{kap_get, KapConfig};
use spyres_next_kap::fast::{FastKap, Routes, Thermo};
use spyres_next_engine::error::MicroError;
use spyres_next_engine::micro::{
    BatchKey, BatchOutput, KapOut, Provider, ProviderKind, ThermoBatch,
};
use spyres_next_num::{CostCounters, Exact, WorkEvent};

use crate::consts::LN10;
use crate::eos::{x_fingerprint, EosSide, OracleEos};

const NAME: &str = "kap (spyres-next-kap over frozen spyres-kap)";

/// The opacity with `Zbase` set and every other option at its MESA
/// default (`gs98`, `gs98_co`, `lowT_fa05_gs98`, electron conduction on):
/// `spyres-next-kap`'s provider, which hands low-T, T-blend, Type 2 and
/// Compton zones to the frozen `spyres-kap` and matches it within 1e-12
/// elsewhere (#2225). If that provider cannot be built, the frozen
/// `kap_get` is called for every zone.
#[derive(Debug, Clone)]
pub struct OracleKap {
    chem_id: Vec<usize>,
    cfg: KapConfig,
    fast: Option<Arc<FastKap>>,
    eos: OracleEos,
    side: EosSide,
}

impl OracleKap {
    /// An opacity for the species `chem_id` at base metallicity `zbase`,
    /// reading `eta` and `ln free_e` from `eos`'s side table.
    #[must_use]
    pub fn new(eos: &OracleEos, zbase: f64) -> Self {
        let cfg = KapConfig {
            zbase,
            ..KapConfig::default()
        };
        let fast = FastKap::new(&cfg, eos.chem_id()).ok().map(Arc::new);
        Self {
            chem_id: eos.chem_id().to_vec(),
            cfg,
            fast,
            eos: eos.clone(),
            side: eos.side(),
        }
    }
}

impl Provider<Exact> for OracleKap {
    type Input = ThermoBatch;
    type Output = KapOut;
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
        out: &mut KapOut,
        (): &mut (),
        work: &mut CostCounters,
    ) -> Result<(), MicroError> {
        let _timer = crate::timers::guard(crate::timers::Slot::Kap);
        input.check(NAME)?;
        let n = input.len();
        out.resize(n);
        let ns = self.chem_id.len();
        // Zones whose EOS side data are missing or stale.
        // Only this batch's zones of the side table (a zone chunk reads
        // its own slice).
        let side: Vec<_> = {
            let all = self.side.lock().map_err(|_| MicroError::Oracle {
                provider: NAME,
                message: "poisoned side table".into(),
            })?;
            let lo = input.first_zone.min(all.len());
            let hi = (input.first_zone + n).min(all.len());
            all[lo..hi].to_vec()
        };
        let stale: Vec<usize> = (0..n)
            .filter(|&k| {
                side.get(k).is_none_or(|z| {
                    z.ln_rho_bits != input.ln_rho[k].to_bits()
                        || z.ln_t_bits != input.ln_t[k].to_bits()
                        || z.x_fp != x_fingerprint(input, k)
                })
            })
            .collect();
        let fresh = if stale.is_empty() {
            Vec::new()
        } else {
            self.eos.raw(input, &stale)?
        };
        let mut xa = vec![0.0; ns];
        let mut j = 0;
        for k in 0..n {
            let (fe, eta) = if stale.get(j) == Some(&k) {
                let r = &fresh[j];
                j += 1;
                (
                    [
                        r.res[I_LN_FREE_E],
                        r.d_dlnd[I_LN_FREE_E],
                        r.d_dln_t[I_LN_FREE_E],
                    ],
                    [r.res[I_ETA], r.d_dlnd[I_ETA], r.d_dln_t[I_ETA]],
                )
            } else {
                let z = side[k];
                (z.lnfree_e, z.eta)
            };
            for (s, v) in xa.iter_mut().enumerate() {
                *v = input.x.get(s, k);
            }
            let log_rho = input.ln_rho[k] / LN10;
            let log_t = input.ln_t[k] / LN10;
            let o = match &self.fast {
                Some(fk) => fk.eval_kap(
                    &xa,
                    &Thermo {
                        log_rho,
                        log_t,
                        lnfree_e: fe,
                        eta,
                    },
                    &mut Routes::default(),
                ),
                None => kap_get(
                    &self.cfg,
                    &self.chem_id,
                    &xa,
                    log_rho,
                    log_t,
                    fe[0],
                    fe[1],
                    fe[2],
                    eta[0],
                    eta[1],
                    eta[2],
                )
                .map(|o| [o.kap, o.dlnkap_dln_rho, o.dlnkap_dln_t]),
            }
            .map_err(|e| MicroError::Oracle {
                provider: NAME,
                message: format!("zone {}: {e}", input.first_zone + k),
            })?;
            let [kap, dlnkap_dln_rho, dlnkap_dln_t] = o;
            out.kap.val[k] = kap;
            out.kap.d_ln_rho[k] = kap * dlnkap_dln_rho;
            out.kap.d_ln_t[k] = kap * dlnkap_dln_t;
        }
        work.record(WorkEvent::ProviderZones, n as u64);
        crate::timers::count(crate::timers::Count::Kap, n as u64);
        Ok(())
    }
}
