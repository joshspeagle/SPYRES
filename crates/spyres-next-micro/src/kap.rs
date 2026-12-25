// SPDX-License-Identifier: GPL-3.0-or-later
//! The frozen Rosseland-mean opacity (radiative tables plus conduction) as
//! an engine provider.

use spyres_eos::{I_ETA, I_LN_FREE_E};
use spyres_kap::{kap_get, KapConfig};
use spyres_next_engine::error::MicroError;
use spyres_next_engine::micro::{
    BatchKey, BatchOutput, KapOut, Provider, ProviderKind, ThermoBatch,
};
use spyres_next_num::{CostCounters, Exact, WorkEvent};

use crate::consts::LN10;
use crate::eos::{x_fingerprint, EosSide, OracleEos};

const NAME: &str = "oracle-kap (frozen spyres-kap)";

/// The frozen opacity with `Zbase` set and every other option at its
/// MESA default (`gs98`, `gs98_co`, `lowT_fa05_gs98`, electron
/// conduction on).
#[derive(Debug, Clone)]
pub struct OracleKap {
    chem_id: Vec<usize>,
    cfg: KapConfig,
    eos: OracleEos,
    side: EosSide,
}

impl OracleKap {
    /// An opacity for the species `chem_id` at base metallicity `zbase`,
    /// reading `eta` and `ln free_e` from `eos`'s side table.
    #[must_use]
    pub fn new(eos: &OracleEos, zbase: f64) -> Self {
        Self {
            chem_id: eos.chem_id().to_vec(),
            cfg: KapConfig {
                zbase,
                ..KapConfig::default()
            },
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
            let o = kap_get(
                &self.cfg,
                &self.chem_id,
                &xa,
                input.ln_rho[k] / LN10,
                input.ln_t[k] / LN10,
                fe[0],
                fe[1],
                fe[2],
                eta[0],
                eta[1],
                eta[2],
            )
            .map_err(|e| MicroError::Oracle {
                provider: NAME,
                message: format!("zone {}: {e}", input.first_zone + k),
            })?;
            out.kap.val[k] = o.kap;
            out.kap.d_ln_rho[k] = o.kap * o.dlnkap_dln_rho;
            out.kap.d_ln_t[k] = o.kap * o.dlnkap_dln_t;
        }
        work.record(WorkEvent::ProviderZones, n as u64);
        crate::timers::count(crate::timers::Count::Kap, n as u64);
        Ok(())
    }
}
