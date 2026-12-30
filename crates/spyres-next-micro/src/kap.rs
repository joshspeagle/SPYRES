// SPDX-License-Identifier: GPL-3.0-or-later
//! The frozen Rosseland-mean opacity (radiative tables plus conduction) as
//! an engine provider.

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
use crate::eos::OracleEos;
use crate::op_mono::{blend_op_mono, OpMonoConfig, OpMonoKap, OpMonoRuntime};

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
    op_mono: Option<Arc<OpMonoRuntime>>,
    /// MESA's `use_simple_es_for_kap`: electron scattering alone
    /// ([`SimpleEs`]); `None` evaluates the tables.
    simple_es: Option<SimpleEs>,
}

/// MESA's `use_simple_es_for_kap` (`kap_support.f90:302-306`): `kap =
/// 0.2 (1 + X)` with zero derivatives, where `X` is the clipped `h1 + h2`
/// mass fraction of `get_XYZ` (`star_utils.f90:2029-2043`), after the
/// checks `get_kap` makes first: the summed carbon, nitrogen, oxygen and
/// neon fractions within `[-1e-6, 1 + 1e-6]` (`kap_support.f90:259-287`).
#[derive(Debug, Clone)]
struct SimpleEs {
    /// Indices of `h1` and `h2` in the species list.
    hydrogen: Vec<usize>,
    /// Proton number of each species (0 when the catalog lacks it).
    z: Vec<usize>,
}

impl SimpleEs {
    fn new(chem_id: &[usize]) -> Self {
        let cat = spyres_chem::NuclideCatalog::builtin_ref();
        let iso = |c: usize| cat.get_by_id(c);
        let hydrogen = chem_id
            .iter()
            .enumerate()
            .filter(|(_, &c)| {
                iso(c).is_some_and(|e| e.z == 1 && (e.n == 0 || e.n == 1))
            })
            .map(|(i, _)| i)
            .collect();
        let z = chem_id.iter().map(|&c| iso(c).map_or(0, |e| e.z)).collect();
        Self { hydrogen, z }
    }

    /// `(kap, 0, 0)` at mass fractions `xa` of zone `zone`.
    fn kap(&self, xa: &[f64], zone: usize) -> Result<[f64; 3], MicroError> {
        const EPS: f64 = 1.0e-6;
        for (label, zz) in [("xc", 6), ("xn", 7), ("xo", 8), ("xne", 10)] {
            let sum: f64 = self
                .z
                .iter()
                .zip(xa)
                .filter(|(&z, _)| z == zz)
                .map(|(_, &x)| x)
                .sum();
            if !(-EPS..=1.0 + EPS).contains(&sum) {
                return Err(MicroError::Oracle {
                    provider: NAME,
                    message: format!(
                        "zone {zone}: get_kap: {label} = {sum} (kap_support.f90:276-287)"
                    ),
                });
            }
        }
        let x: f64 = self.hydrogen.iter().map(|&i| xa[i]).sum();
        Ok([0.2 * (1.0 + x.clamp(0.0, 1.0)), 0.0, 0.0])
    }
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
            op_mono: None,
            simple_es: None,
        })
    }

    /// Turns MESA's `use_simple_es_for_kap` on or off: on, every zone's
    /// opacity is electron scattering alone, `0.2 (1 + X)` with zero
    /// derivatives (`kap_support.f90:302-306`), before the OP mono and
    /// table opacities, as in MESA's `get_kap`.
    #[must_use]
    pub fn with_simple_es(mut self, on: bool) -> Self {
        self.simple_es = on.then(|| SimpleEs::new(&self.chem_id));
        self
    }

    /// Whether MESA's `use_simple_es_for_kap` is on.
    #[must_use]
    pub const fn simple_es(&self) -> bool {
        self.simple_es.is_some()
    }

    /// Attaches optional OP monochromatic opacity settings
    /// (`op_mono_method = 'hu'` or `'mombarg'`). Inactive configs leave
    /// `op_mono` unset with zero overhead.
    ///
    /// # Errors
    /// When `cfg` holds an unknown species or invalid `op_mono_method`.
    pub fn with_op_mono(
        self,
        cfg: Option<&OpMonoConfig>,
    ) -> Result<Self, MicroError> {
        self.with_op_mono_and_factors(cfg, None)
    }

    /// As [`Self::with_op_mono`], also installing optional per-species
    /// `op_mono_factors` (`set_op_mono_factors`).
    ///
    /// # Errors
    /// When `cfg` holds an unknown species, `op_mono_method` is invalid, or
    /// `factors` fails validation.
    pub fn with_op_mono_and_factors(
        mut self,
        cfg: Option<&OpMonoConfig>,
        factors: Option<Vec<f64>>,
    ) -> Result<Self, MicroError> {
        self.op_mono = match cfg {
            Some(c) if c.is_active() => {
                let mut rt = OpMonoRuntime::new(c, &self.chem_id).map_err(
                    |message| MicroError::Oracle {
                        provider: NAME,
                        message,
                    },
                )?;
                if let Some(f) = factors {
                    rt = rt.with_factors(f).map_err(|message| {
                        MicroError::Oracle {
                            provider: NAME,
                            message,
                        }
                    })?;
                }
                Some(Arc::new(rt))
            }
            _ => None,
        };
        Ok(self)
    }

    /// Initializes or refreshes the Mombarg kappa grid from centre mass
    /// fractions `xa_center` (no-op unless active `'mombarg'`).
    ///
    /// # Errors
    /// When the master grid is missing or fails to load/build.
    pub fn prepare_mombarg(&self, xa_center: &[f64]) -> Result<(), MicroError> {
        if let Some(rt) = &self.op_mono {
            rt.prepare_mombarg(xa_center).map_err(|message| {
                MicroError::Oracle {
                    provider: NAME,
                    message,
                }
            })?;
        }
        Ok(())
    }

    /// The attached OP mono configuration, if active.
    #[must_use]
    pub fn op_mono(&self) -> Option<&OpMonoConfig> {
        self.op_mono.as_deref().map(OpMonoRuntime::config)
    }

    /// The attached OP mono runtime handle, if active.
    #[must_use]
    pub fn op_mono_runtime(&self) -> Option<Arc<OpMonoRuntime>> {
        self.op_mono.clone()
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
        if let Some(es) = &self.simple_es {
            return es.kap(xa, zone);
        }
        let log_rho = ln_rho / LN10;
        let log_t = ln_t / LN10;
        let op_mono_res = match &self.op_mono {
            Some(rt) => Some(
                rt.eval_zone(&self.cfg, xa, log_rho, log_t, zone).map_err(
                    |message| MicroError::Oracle {
                        provider: NAME,
                        message,
                    },
                )?,
            ),
            None => None,
        };
        if let Some(OpMonoKap::OpMono {
            kap,
            dlnkap_dlnd,
            dlnkap_dlnt,
        }) = op_mono_res
        {
            return Ok([kap, dlnkap_dlnd, dlnkap_dlnt]);
        }
        let std_out = match &self.fast {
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
        })?;
        if let Some(OpMonoKap::Blend { beta, lnkap_op }) = op_mono_res {
            let (kap, drho, dt) = blend_op_mono(
                beta, lnkap_op, std_out[0], std_out[1], std_out[2],
            );
            Ok([kap, drho, dt])
        } else {
            Ok(std_out)
        }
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
        let q = self.eos.side_quantities(input)?;
        let mut xa = vec![0.0; ns];
        for k in 0..n {
            let (fe, eta) = q[k];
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
    fn simple_es_is_0_2_times_1_plus_h1_and_h2_and_refuses_bad_cno_fractions() {
        let cat = spyres_chem::NuclideCatalog::builtin_ref();
        let id = |n: &str| cat.get_by_name(n).expect(n).chem_id;
        let es =
            super::SimpleEs::new(&[id("h1"), id("h2"), id("he4"), id("c12")]);
        let [k, dr, dt] = es.kap(&[0.5, 0.1, 0.3, 0.1], 0).unwrap();
        assert_eq!(k.to_bits(), (0.2_f64 * (1.0 + (0.5 + 0.1))).to_bits());
        assert_eq!((dr, dt), (0.0, 0.0));
        // X is clipped to [0, 1] (`star_utils.f90:2037`).
        let [k, _, _] = es.kap(&[0.9, 0.2, 0.0, 0.0], 0).unwrap();
        assert_eq!(k.to_bits(), 0.4_f64.to_bits());
        // A carbon fraction above 1 + 1e-6 fails, as get_kap's check.
        let e = es.kap(&[0.0, 0.0, 0.0, 1.00001], 3).unwrap_err();
        assert!(e.to_string().contains("xc"), "{e}");
    }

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
