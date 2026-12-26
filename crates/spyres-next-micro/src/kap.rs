// SPDX-License-Identifier: GPL-3.0-or-later
//! The frozen Rosseland-mean opacity (radiative tables plus conduction) as
//! an engine provider.

use spyres_eos::{I_ETA, I_LN_FREE_E};
use std::sync::Arc;

use spyres_kap::kap_get;
pub use spyres_kap::{
    KapCoOption, KapConfig, KapError, KapLowTOption, KapOption,
};
use spyres_next_engine::error::MicroError;
use spyres_next_engine::micro::{
    BatchKey, BatchOutput, KapOut, Provider, ProviderKind, ThermoBatch,
};
use spyres_next_kap::fast::{FastKap, Routes, Thermo};
use spyres_next_num::{CostCounters, Exact, WorkEvent};

use crate::consts::LN10;
use crate::eos::{x_fingerprint, EosSide, OracleEos};

const NAME: &str = "kap (spyres-next-kap over frozen spyres-kap)";

/// Which opacity a run evaluates (`#2225`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KapSource {
    /// `spyres-next-kap`'s provider (the default).
    #[default]
    Fast,
    /// The frozen `kap_get` for every zone, by explicit choice only.
    Frozen,
}

impl KapSource {
    /// A one-line description for run outputs.
    #[must_use]
    pub const fn describe(self) -> &'static str {
        match self {
            Self::Fast => {
                "spyres-next-kap (frozen spyres-kap for low-T, T-blend, Type 2 and Compton zones)"
            }
            Self::Frozen => "frozen spyres-kap kap_get for every zone",
        }
    }
}

/// The opacity under a [`KapConfig`] (the case's table prefixes, `Zbase`,
/// Type 2 and blend settings; MESA's defaults otherwise). With [`KapSource::Fast`] it is `spyres-next-kap`'s provider, which
/// hands low-T, T-blend, Type 2 and Compton zones to the frozen
/// `spyres-kap` and matches it within 1e-12 elsewhere; with
/// [`KapSource::Frozen`] the frozen `kap_get` is called for every zone
/// (#2225). There is no silent stand-in: a fast provider that cannot be
/// built is an error.
#[derive(Debug, Clone)]
pub struct OracleKap {
    chem_id: Vec<usize>,
    cfg: KapConfig,
    fast: Option<Arc<FastKap>>,
    eos: OracleEos,
    side: EosSide,
}

impl OracleKap {
    /// An opacity for the species of `eos` under `cfg` from `source`,
    /// reading `eta` and `ln free_e` from `eos`'s side table.
    ///
    /// # Errors
    /// With [`KapSource::Fast`], when the fast provider cannot be built (a
    /// species it does not know, a table it cannot load); the message
    /// names the species, the table set, `Zbase` and the failing table or
    /// composition.
    pub fn new(
        eos: &OracleEos,
        cfg: &KapConfig,
        source: KapSource,
    ) -> Result<Self, MicroError> {
        let cfg = cfg.clone();
        let zbase = cfg.zbase;
        let fast = match source {
            KapSource::Fast => Some(Arc::new(
                FastKap::new(&cfg, eos.chem_id()).map_err(|e| {
                    MicroError::Oracle {
                        provider: NAME,
                        message: format!(
                            "fast opacity for chem ids {:?} with {} tables at Zbase {zbase}: {e}",
                            eos.chem_id(),
                            describe_tables(&cfg)
                        ),
                    }
                })?,
            )),
            KapSource::Frozen => None,
        };
        Ok(Self {
            chem_id: eos.chem_id().to_vec(),
            cfg,
            fast,
            eos: eos.clone(),
            side: eos.side(),
        })
    }

    /// `(kap, dlnkap/dln rho, dlnkap/dln T)` of one zone `zone` (for
    /// messages) at mass fractions `xa`, `ln rho`, `ln T`, with `ln free_e`
    /// and `eta` and their `(d/d ln rho, d/d ln T)` from its EOS.
    ///
    /// # Errors
    /// When the opacity fails at that point.
    pub fn zone(
        &self,
        xa: &[f64],
        ln_rho: f64,
        ln_t: f64,
        lnfree_e: [f64; 3],
        eta: [f64; 3],
        zone: usize,
    ) -> Result<[f64; 3], MicroError> {
        let log_rho = ln_rho / LN10;
        let log_t = ln_t / LN10;
        match &self.fast {
            Some(fk) => fk.eval_kap(
                xa,
                &Thermo {
                    log_rho,
                    log_t,
                    lnfree_e,
                    eta,
                },
                &mut Routes::default(),
            ),
            None => kap_get(
                &self.cfg,
                &self.chem_id,
                xa,
                log_rho,
                log_t,
                lnfree_e[0],
                lnfree_e[1],
                lnfree_e[2],
                eta[0],
                eta[1],
                eta[2],
            )
            .map(|o| [o.kap, o.dlnkap_dln_rho, o.dlnkap_dln_t]),
        }
        .map_err(|e| MicroError::Oracle {
            provider: NAME,
            message: format!("zone {zone}: {e}"),
        })
    }

    /// The configuration this provider evaluates.
    #[must_use]
    pub const fn config(&self) -> &KapConfig {
        &self.cfg
    }

    /// The opacity this provider evaluates.
    #[must_use]
    pub const fn source(&self) -> KapSource {
        if self.fast.is_some() {
            KapSource::Fast
        } else {
            KapSource::Frozen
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
            let o = self.zone(
                &xa,
                input.ln_rho[k],
                input.ln_t[k],
                fe,
                eta,
                input.first_zone + k,
            )?;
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

/// The table sets of `cfg`, as MESA's prefixes:
/// `kap_file_prefix/kap_CO_prefix/kap_lowT_prefix` (and the `AESOPUS`
/// file when that low-T option is chosen).
#[must_use]
pub fn describe_tables(cfg: &KapConfig) -> String {
    let mut s = format!(
        "{}/{}/{}",
        cfg.kap_option.prefix(),
        cfg.kap_co_option.prefix(),
        cfg.kap_low_t_option.prefix()
    );
    if cfg.kap_low_t_option == KapLowTOption::Aesopus {
        s = format!("{s} ({})", cfg.aesopus_filename);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::{KapConfig, KapSource, OracleKap};
    use crate::eos::OracleEos;

    #[test]
    fn fast_opacity_that_cannot_be_built_is_an_error_naming_the_composition() {
        let eos = OracleEos::new(vec![usize::MAX]);
        let cfg = KapConfig {
            zbase: 0.02,
            ..KapConfig::default()
        };
        let err = OracleKap::new(&eos, &cfg, KapSource::Fast)
            .expect_err("an unknown species must not fall back");
        let msg = err.to_string();
        assert!(
            msg.contains("InvalidComposition") && msg.contains("chem ids"),
            "{msg}"
        );
        let frozen = OracleKap::new(&eos, &cfg, KapSource::Frozen)
            .expect("the frozen opacity is chosen explicitly");
        assert_eq!(frozen.source(), KapSource::Frozen);
    }
}
