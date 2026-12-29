// SPDX-License-Identifier: GPL-3.0-or-later
//! The `eosDT` blend as an engine EOS provider, evaluated by
//! `spyres-next-eos` (#2225): the combined `FreeEOS` table where the blend
//! uses only `FreeEOS`, the frozen cascade elsewhere.

use std::sync::{Arc, Mutex};

use spyres_eos::{
    EosConfig, I_CHI_RHO, I_CHI_T, I_CP, I_ETA, I_GAMMA1, I_GRAD_AD, I_LN_E,
    I_LN_FREE_E, I_LN_PGAS, I_LN_S,
};
use spyres_next_engine::error::MicroError;
use spyres_next_engine::micro::{
    BatchKey, BatchOutput, EosOut, Provider, ProviderKind, ThermoBatch,
};
use spyres_next_eos::{FastEos, SkyePhaseMode, ZoneEos};
use spyres_next_num::{CostCounters, Exact, MathPolicy, WorkEvent};

use crate::consts::CRAD;

const NAME: &str = "eos (spyres-next-eos over frozen spyres-eos)";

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

/// `([ln free_e, d/d ln rho, d/d ln T], [eta, d/d ln rho, d/d ln T])` of
/// one zone, as [`OracleEos::side_quantities`] returns them.
pub type SideQuantities = ([f64; 3], [f64; 3]);

/// The frozen EOS (`eosDT` with the default blend controls).
#[derive(Debug, Clone)]
pub struct OracleEos {
    chem_id: Vec<usize>,
    side: EosSide,
    fast: Option<Arc<FastEos>>,
    cfg: EosConfig,
}

impl OracleEos {
    /// An EOS for the species with frozen chemical ids `chem_id`.
    #[must_use]
    pub fn new(chem_id: Vec<usize>) -> Self {
        let fast = FastEos::new(chem_id.clone()).ok().map(Arc::new);
        Self {
            chem_id,
            side: Arc::new(Mutex::new(Vec::new())),
            fast,
            cfg: EosConfig::default(),
        }
    }

    /// Rebuilds with the `eosDT` controls `cfg`, keeping the `Skye` phase
    /// mode, when they differ from the current controls. Controls other
    /// than the defaults, apart from the `Skye` solid mixing rule, run every
    /// zone through the frozen cascade ([`FastEos::with_config`]).
    #[must_use]
    pub fn with_eos_config(mut self, cfg: EosConfig) -> Self {
        if cfg == self.cfg {
            return self;
        }
        let mode = self.fast.as_ref().map(|f| f.phase_mode());
        self.fast =
            FastEos::with_config(self.chem_id.clone(), cfg)
                .ok()
                .map(|f| match mode {
                    Some(m) => Arc::new(f.with_phase_mode(m)),
                    None => Arc::new(f),
                });
        self.cfg = cfg;
        self
    }

    /// The `eosDT` controls it evaluates with.
    #[must_use]
    pub fn eos_config(&self) -> &EosConfig {
        &self.cfg
    }

    /// Rebuilds with the given `Skye` phase-transition mode when it differs
    /// from the current mode.
    #[must_use]
    pub fn with_skye_phase_mode(mut self, mode: SkyePhaseMode) -> Self {
        if self.fast.as_ref().is_some_and(|f| f.phase_mode() == mode) {
            return self;
        }
        self.fast = FastEos::with_config(self.chem_id.clone(), self.cfg)
            .ok()
            .map(|f| Arc::new(f.with_phase_mode(mode)));
        self
    }

    /// The side table the opacity oracle reads.
    #[must_use]
    pub fn side(&self) -> EosSide {
        Arc::clone(&self.side)
    }

    /// The EOS it evaluates (`None` when it could not be built: unknown
    /// species or a missing HELM table).
    #[must_use]
    pub fn fast(&self) -> Option<&Arc<FastEos>> {
        self.fast.as_ref()
    }

    /// Whether the fast EOS tables are active for this configuration.
    #[must_use]
    pub fn shortcuts_active(&self) -> bool {
        self.fast.as_ref().is_some_and(|f| f.shortcuts_active())
    }

    /// Why the fast EOS tables are disabled for this configuration, if they
    /// are.
    #[must_use]
    pub fn fast_eos_off_reason(&self) -> Option<String> {
        self.fast.as_ref().and_then(|f| f.fast_eos_off_reason())
    }

    /// Whether a non-default `EosConfig` bypasses smooth `Skye` freezing.
    #[must_use]
    pub fn smooth_blur_bypassed(&self) -> bool {
        self.fast.as_ref().is_some_and(|f| f.smooth_blur_bypassed())
    }

    /// Frozen chemical ids, in network order.
    #[must_use]
    pub fn chem_id(&self) -> &[usize] {
        &self.chem_id
    }

    /// `ln free_e` and `eta`, each with its partials in `ln rho` and
    /// `ln T`, for every zone of `input`: from the side table where its
    /// entry belongs to the zone's inputs (the same `ln rho`, `ln T` and
    /// composition bits), else by evaluating the EOS. The side table is
    /// left as it was.
    ///
    /// # Errors
    /// A poisoned side table, or as [`OracleEos::raw`].
    pub fn side_quantities(
        &self,
        input: &ThermoBatch,
    ) -> Result<Vec<SideQuantities>, MicroError> {
        let n = input.len();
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
            self.raw(input, &stale)?
        };
        let mut j = 0;
        Ok((0..n)
            .map(|k| {
                if stale.get(j) == Some(&k) {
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
                    (side[k].lnfree_e, side[k].eta)
                }
            })
            .collect())
    }

    /// Sets `input.eta` to every zone's degeneracy with its partials
    /// (`[eta, d/d ln rho, d/d ln T]`), as [`OracleEos::side_quantities`]
    /// finds it: the network's weak rates read it (#2205).
    ///
    /// # Errors
    /// As [`OracleEos::side_quantities`].
    pub fn fill_eta(&self, input: &mut ThermoBatch) -> Result<(), MicroError> {
        let q = self.side_quantities(input)?;
        input.eta.clear();
        input.eta.extend(q.iter().map(|z| z.1));
        Ok(())
    }

    /// Electron degeneracy `eta` for each global zone index in `zones`,
    /// reusing [`Self::side`] bit for bit wherever `(ln_rho, ln_t, x)`
    /// match and evaluating only stale zones without overwriting the side
    /// table. Returns `(etas, stale_count)`.
    ///
    /// # Errors
    /// A poisoned side table, or as [`OracleEos::raw`].
    pub fn eta_at_zones(
        &self,
        ln_rho: &[f64],
        ln_t: &[f64],
        x: &spyres_next_engine::state::SpeciesMajor,
        zones: &[usize],
    ) -> Result<(Vec<f64>, usize), MicroError> {
        let n = zones.len();
        let ns = x.n_species();
        let fp = |k: usize| {
            (0..ns).fold(0_u64, |a, s| a.wrapping_add(x.get(s, k).to_bits()))
        };
        let side = self.side.lock().map_err(|_| MicroError::Oracle {
            provider: NAME,
            message: "poisoned side table".into(),
        })?;
        let mut out = vec![0.0_f64; n];
        let mut stale: Vec<(usize, usize)> = Vec::new();
        for (j, &k) in zones.iter().enumerate() {
            let hit = side.get(k).filter(|z| {
                z.ln_rho_bits == ln_rho[k].to_bits()
                    && z.ln_t_bits == ln_t[k].to_bits()
                    && z.x_fp == fp(k)
            });
            if let Some(z) = hit {
                out[j] = z.eta[0];
            } else {
                stale.push((j, k));
            }
        }
        drop(side);
        let stale_count = stale.len();
        if !stale.is_empty() {
            let mut batch = ThermoBatch {
                first_zone: 0,
                ln_rho: Vec::with_capacity(stale_count),
                ln_t: Vec::with_capacity(stale_count),
                abar: vec![0.0; stale_count],
                zbar: vec![0.0; stale_count],
                x: spyres_next_engine::state::SpeciesMajor::zeros(
                    ns,
                    stale_count,
                ),
                eta: Vec::new(),
            };
            for (bi, &(_, k)) in stale.iter().enumerate() {
                batch.ln_rho.push(ln_rho[k]);
                batch.ln_t.push(ln_t[k]);
                for s in 0..ns {
                    batch.x.set(s, bi, x.get(s, k));
                }
            }
            let idx: Vec<usize> = (0..stale_count).collect();
            let fresh = self.raw(&batch, &idx)?;
            for ((j, _), r) in stale.into_iter().zip(fresh) {
                out[j] = r.res[I_ETA];
            }
        }
        Ok((out, stale_count))
    }

    /// Evaluates the EOS on zones `zones` of `input`, one result per zone.
    pub(crate) fn raw(
        &self,
        input: &ThermoBatch,
        zones: &[usize],
    ) -> Result<Vec<ZoneEos>, MicroError> {
        self.raw_map(input, zones, |r, _, _, _| r)
    }

    /// [`OracleEos::raw`] with `post(result, ln_rho, ln_t, x)` applied to
    /// each zone's result inside its pool task (`#2225`).
    pub(crate) fn raw_map<T, G>(
        &self,
        input: &ThermoBatch,
        zones: &[usize],
        post: G,
    ) -> Result<Vec<T>, MicroError>
    where
        T: Send + 'static,
        G: Fn(ZoneEos, f64, f64, &[f64]) -> T + Send + Sync + 'static,
    {
        let fast = self.fast.as_ref().ok_or(MicroError::Oracle {
            provider: NAME,
            message: "unknown species or missing HELM table".into(),
        })?;
        // Chunks of zones on the spinning pool (`crate::pool`), collected
        // in zone order: every zone is evaluated on its own, so the result
        // does not depend on the thread count (#2225).
        let ns = self.chem_id.len();
        let m = zones.len();
        let chunk = crate::chunked::DEFAULT_CHUNK;
        let n_chunks = m.div_ceil(chunk);
        let pool = crate::pool::global();
        let eval = move |fast: &FastEos,
                         ln_rho: &[f64],
                         ln_t: &[f64],
                         xa: &[f64],
                         zone: &[usize]| {
            let mut part = Vec::with_capacity(zone.len());
            for (j, &z) in zone.iter().enumerate() {
                let x = &xa[j * ns..(j + 1) * ns];
                let r = fast.eval_zone(ln_rho[j], ln_t[j], x, z)?;
                part.push(post(r, ln_rho[j], ln_t[j], x));
            }
            Ok::<_, MicroError>(part)
        };
        // Inputs of the requested zones, owned so that pool jobs can hold them.
        let ln_rho: Vec<f64> = zones.iter().map(|&k| input.ln_rho[k]).collect();
        let ln_t: Vec<f64> = zones.iter().map(|&k| input.ln_t[k]).collect();
        let zone_ids: Vec<usize> =
            zones.iter().map(|&k| input.first_zone + k).collect();
        let mut xa = Vec::with_capacity(m * ns);
        for &k in zones {
            xa.extend((0..ns).map(|s| input.x.get(s, k)));
        }
        if n_chunks <= 1 || pool.threads() <= 1 {
            return eval(fast, &ln_rho, &ln_t, &xa, &zone_ids);
        }
        let data = Arc::new((Arc::clone(fast), ln_rho, ln_t, xa, zone_ids));
        let results = crate::pool::map_chunks(pool, n_chunks, move |c| {
            let (fast, ln_rho, ln_t, xa, zone_ids) = &*data;
            let r = c * chunk..((c + 1) * chunk).min(m);
            eval(
                fast,
                &ln_rho[r.clone()],
                &ln_t[r.clone()],
                &xa[r.start * ns..r.end * ns],
                &zone_ids[r],
            )
        });
        let mut out = Vec::with_capacity(m);
        for c in results {
            out.extend(c?);
        }
        Ok(out)
    }
}

/// One zone's EOS output: value, `d/d ln rho` and `d/d ln T` of ln P
/// (total), e, s, `grad_ad`, cp, `gamma1`, `chi_rho`, `chi_T` and
/// `delta = chi_T / chi_rho`, in that order, and its side-table entry.
pub type FinishedZone = ([[f64; 3]; 9], EosSideZone);

/// The outputs of one zone from its raw result `r` at `ln_rho`, `ln_t`
/// with mass fractions `x` (`#2225`).
#[must_use]
pub fn finish_zone(
    r: &ZoneEos,
    ln_rho: f64,
    ln_t: f64,
    x: &[f64],
) -> FinishedZone {
    // Total pressure: Pgas from the EOS plus Prad = a T^4 / 3.
    let t = Exact::exp(ln_t);
    let t2 = t * t;
    let prad = CRAD * t2 * t2 / 3.0;
    let pgas = Exact::exp(r.res[I_LN_PGAS]);
    let p = pgas + prad;
    let fg = pgas / p;
    let ln_p = [
        Exact::ln(p),
        fg * r.d_dlnd[I_LN_PGAS],
        fg * r.d_dln_t[I_LN_PGAS] + 4.0 * prad / p,
    ];
    let e = Exact::exp(r.res[I_LN_E]);
    let s = Exact::exp(r.res[I_LN_S]);
    let raw = |i: usize| [r.res[i], r.d_dlnd[i], r.d_dln_t[i]];
    let (cr, ct) = (r.res[I_CHI_RHO], r.res[I_CHI_T]);
    let d = ct / cr;
    let fields = [
        ln_p,
        [e, e * r.d_dlnd[I_LN_E], e * r.d_dln_t[I_LN_E]],
        [s, s * r.d_dlnd[I_LN_S], s * r.d_dln_t[I_LN_S]],
        raw(I_GRAD_AD),
        raw(I_CP),
        raw(I_GAMMA1),
        raw(I_CHI_RHO),
        raw(I_CHI_T),
        [
            d,
            (r.d_dlnd[I_CHI_T] - d * r.d_dlnd[I_CHI_RHO]) / cr,
            (r.d_dln_t[I_CHI_T] - d * r.d_dln_t[I_CHI_RHO]) / cr,
        ],
    ];
    let side = EosSideZone {
        ln_rho_bits: ln_rho.to_bits(),
        ln_t_bits: ln_t.to_bits(),
        x_fp: x.iter().fold(0_u64, |a, v| a.wrapping_add(v.to_bits())),
        lnfree_e: raw(I_LN_FREE_E),
        eta: raw(I_ETA),
    };
    (fields, side)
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
        let res = self.raw_map(input, &zones, |r, lr, lt, x| {
            finish_zone(&r, lr, lt, x)
        })?;
        let mut side = self.side.lock().map_err(|_| MicroError::Oracle {
            provider: NAME,
            message: "poisoned side table".into(),
        })?;
        let need = input.first_zone + n;
        if side.len() < need {
            side.resize(need, EosSideZone::default());
        }
        for (k, (f, sz)) in res.iter().enumerate() {
            for (field, v) in [
                &mut out.ln_p,
                &mut out.e,
                &mut out.s,
                &mut out.grad_ad,
                &mut out.cp,
                &mut out.gamma1,
                &mut out.chi_rho,
                &mut out.chi_t,
                &mut out.delta,
            ]
            .into_iter()
            .zip(f)
            {
                field.val[k] = v[0];
                field.d_ln_rho[k] = v[1];
                field.d_ln_t[k] = v[2];
            }
            side[input.first_zone + k] = *sz;
        }
        work.record(WorkEvent::ProviderZones, n as u64);
        crate::timers::count(crate::timers::Count::Eos, n as u64);
        Ok(())
    }
}

#[cfg(test)]
mod eta_reuse_tests {
    use super::*;
    use spyres_next_engine::state::SpeciesMajor;

    #[test]
    fn eta_at_zones_reuses_side_table_with_zero_evals_and_matches_bits() {
        let eos = OracleEos::new(vec![1, 2]);
        let ln_rho = vec![0.0_f64, 1.0, 2.0];
        let ln_t = vec![14.0_f64, 14.5, 15.0];
        let mut x = SpeciesMajor::zeros(2, 3);
        for k in 0..3 {
            x.set(0, k, 0.7);
            x.set(1, k, 0.3);
        }
        let fp = |k: usize| {
            (0..2).fold(0_u64, |a, s| a.wrapping_add(x.get(s, k).to_bits()))
        };
        let want = [1.25_f64, 2.5, 3.75];
        {
            let mut side = eos.side.lock().unwrap();
            for k in 0..3 {
                side.push(EosSideZone {
                    ln_rho_bits: ln_rho[k].to_bits(),
                    ln_t_bits: ln_t[k].to_bits(),
                    x_fp: fp(k),
                    lnfree_e: [0.0; 3],
                    eta: [want[k], 0.0, 0.0],
                });
            }
        }
        let (got, stale) =
            eos.eta_at_zones(&ln_rho, &ln_t, &x, &[0, 2]).unwrap();
        assert_eq!(stale, 0);
        assert_eq!(got[0].to_bits(), want[0].to_bits());
        assert_eq!(got[1].to_bits(), want[2].to_bits());
    }
}
