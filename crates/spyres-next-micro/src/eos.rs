// SPDX-License-Identifier: GPL-3.0-or-later
//! The frozen `eosDT` blend as an engine EOS provider.

use std::sync::{Arc, Mutex};

use spyres_eos::{
    eos_dt_get_zones_with_logs, EosConfig, HelmTable, I_CHI_RHO, I_CHI_T, I_CP,
    I_ETA, I_GAMMA1, I_GRAD_AD, I_LN_E, I_LN_FREE_E, I_LN_PGAS, I_LN_S,
};
use spyres_next_engine::error::MicroError;
use spyres_next_engine::micro::{
    BatchKey, BatchOutput, EosOut, Provider, ProviderKind, ThermoBatch,
};
use spyres_next_num::{CostCounters, Exact, MathPolicy, WorkEvent};

use crate::consts::{CRAD, LN10};

const NAME: &str = "oracle-eos (frozen spyres-eos)";

/// EOS quantities the opacity needs, per zone, with the inputs they
/// belong to.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EosSideZone {
    /// Bits of the `ln rho` evaluated.
    pub ln_rho_bits: u64,
    /// Bits of the `ln T` evaluated.
    pub ln_t_bits: u64,
    /// Bits of the zone's mass fractions, summed as integers (a cheap
    /// composition fingerprint).
    pub x_fp: u64,
    /// `ln free_e` and its partials in `ln rho`, `ln T`.
    pub lnfree_e: [f64; 3],
    /// Degeneracy `eta` and its partials in `ln rho`, `ln T`.
    pub eta: [f64; 3],
}

/// Side table shared by [`OracleEos`] and the opacity oracle, indexed by
/// global zone.
pub type EosSide = Arc<Mutex<Vec<EosSideZone>>>;

/// The frozen EOS (`eosDT` with the default blend controls).
#[derive(Debug, Clone)]
pub struct OracleEos {
    chem_id: Vec<usize>,
    cfg: EosConfig,
    side: EosSide,
}

impl OracleEos {
    /// An EOS for the species with frozen chemical ids `chem_id`.
    #[must_use]
    pub fn new(chem_id: Vec<usize>) -> Self {
        Self {
            chem_id,
            cfg: EosConfig::default(),
            side: Arc::new(Mutex::new(Vec::new())),
        }
    }

    /// The side table the opacity oracle reads.
    #[must_use]
    pub fn side(&self) -> EosSide {
        Arc::clone(&self.side)
    }

    /// Frozen chemical ids, in network order.
    #[must_use]
    pub fn chem_id(&self) -> &[usize] {
        &self.chem_id
    }

    /// Evaluates the raw frozen EOS on zones of `input`, returning one
    /// result per zone.
    pub(crate) fn raw(
        chem_id: &[usize],
        cfg: &EosConfig,
        input: &ThermoBatch,
        zones: &[usize],
    ) -> Result<Vec<spyres_eos::EosEvalOutput>, MicroError> {
        let ht = HelmTable::builtin().map_err(|e| MicroError::Oracle {
            provider: NAME,
            message: e.to_string(),
        })?;
        let ns = chem_id.len();
        let n = zones.len();
        let (mut rho, mut lrho, mut t, mut lt) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        let mut xa = Vec::with_capacity(n * ns);
        for &k in zones {
            let (a, b) = (input.ln_rho[k], input.ln_t[k]);
            if !(a.is_finite() && b.is_finite()) {
                return Err(MicroError::OutOfDomain {
                    provider: NAME,
                    zone: input.first_zone + k,
                });
            }
            rho.push(Exact::exp(a));
            lrho.push(a / LN10);
            t.push(Exact::exp(b));
            lt.push(b / LN10);
            for s in 0..ns {
                xa.push(input.x.get(s, k));
            }
        }
        eos_dt_get_zones_with_logs(ht, &rho, &lrho, &t, &lt, chem_id, &xa, cfg)
            .map_err(|e| MicroError::Oracle {
                provider: NAME,
                message: e.to_string(),
            })
    }

    pub(crate) fn cfg(&self) -> &EosConfig {
        &self.cfg
    }
}

/// Composition fingerprint of zone `k`.
pub(crate) fn x_fingerprint(input: &ThermoBatch, k: usize) -> u64 {
    (0..input.x.n_species())
        .fold(0_u64, |a, s| a.wrapping_add(input.x.get(s, k).to_bits()))
}

impl Provider<Exact> for OracleEos {
    type Input = ThermoBatch;
    type Output = EosOut;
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
        out: &mut EosOut,
        (): &mut (),
        work: &mut CostCounters,
    ) -> Result<(), MicroError> {
        let _timer = crate::timers::guard(crate::timers::Slot::Eos);
        input.check(NAME)?;
        if input.x.n_species() != self.chem_id.len() {
            return Err(MicroError::Shape { provider: NAME });
        }
        let n = input.len();
        out.resize(n);
        let zones: Vec<usize> = (0..n).collect();
        let res = Self::raw(&self.chem_id, &self.cfg, input, &zones)?;
        let mut side = self.side.lock().map_err(|_| MicroError::Oracle {
            provider: NAME,
            message: "poisoned side table".into(),
        })?;
        let need = input.first_zone + n;
        if side.len() < need {
            side.resize(need, EosSideZone::default());
        }
        for (k, r) in res.iter().enumerate() {
            let set = |f: &mut spyres_next_engine::micro::Field,
                       v: f64,
                       dr: f64,
                       dt: f64| {
                f.val[k] = v;
                f.d_ln_rho[k] = dr;
                f.d_ln_t[k] = dt;
            };
            // Total pressure: Pgas from the EOS plus Prad = a T^4 / 3.
            let ln_t = input.ln_t[k];
            let t = Exact::exp(ln_t);
            let t2 = t * t;
            let prad = CRAD * t2 * t2 / 3.0;
            let pgas = Exact::exp(r.res[I_LN_PGAS]);
            let p = pgas + prad;
            let fg = pgas / p;
            set(
                &mut out.ln_p,
                Exact::ln(p),
                fg * r.d_dlnd[I_LN_PGAS],
                fg * r.d_dln_t[I_LN_PGAS] + 4.0 * prad / p,
            );
            let e = Exact::exp(r.res[I_LN_E]);
            set(&mut out.e, e, e * r.d_dlnd[I_LN_E], e * r.d_dln_t[I_LN_E]);
            let s = Exact::exp(r.res[I_LN_S]);
            set(&mut out.s, s, s * r.d_dlnd[I_LN_S], s * r.d_dln_t[I_LN_S]);
            for (f, i) in [
                (&mut out.grad_ad, I_GRAD_AD),
                (&mut out.cp, I_CP),
                (&mut out.gamma1, I_GAMMA1),
                (&mut out.chi_rho, I_CHI_RHO),
                (&mut out.chi_t, I_CHI_T),
            ] {
                set(f, r.res[i], r.d_dlnd[i], r.d_dln_t[i]);
            }
            let (cr, ct) = (r.res[I_CHI_RHO], r.res[I_CHI_T]);
            let d = ct / cr;
            set(
                &mut out.delta,
                d,
                (r.d_dlnd[I_CHI_T] - d * r.d_dlnd[I_CHI_RHO]) / cr,
                (r.d_dln_t[I_CHI_T] - d * r.d_dln_t[I_CHI_RHO]) / cr,
            );
            side[input.first_zone + k] = EosSideZone {
                ln_rho_bits: input.ln_rho[k].to_bits(),
                ln_t_bits: ln_t.to_bits(),
                x_fp: x_fingerprint(input, k),
                lnfree_e: [
                    r.res[I_LN_FREE_E],
                    r.d_dlnd[I_LN_FREE_E],
                    r.d_dln_t[I_LN_FREE_E],
                ],
                eta: [r.res[I_ETA], r.d_dlnd[I_ETA], r.d_dln_t[I_ETA]],
            };
        }
        work.record(WorkEvent::ProviderZones, n as u64);
        crate::timers::count(crate::timers::Count::Eos, n as u64);
        Ok(())
    }
}
