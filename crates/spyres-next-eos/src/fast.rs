// SPDX-License-Identifier: GPL-3.0-or-later
//! The equation-of-state provider (#2225).
//!
//! Each zone first decides which components of the frozen `eosDT` blend it
//! uses. A zone that the blend gives entirely to `FreeEOS` goes through the
//! combined table ([`crate::table`]). Every other zone runs the frozen cascade
//! itself (labelled: `spyres-eos`, `eos_dt_get_from_weights_with_tables`)
//! with weights computed once per provider.
//!
//! The blend-fraction shortcut is exact. In the default blend (no `CMS`, no
//! `PC`, the polygon form of the `Skye` blend) the `Skye` fraction is 1 with
//! zero partials whenever the point lies more than the blend width outside
//! the `Skye` polygon (`get_Skye_alfa`, `eos/private/skye.f90:36-117`). The
//! polygon lies inside `{log T >= T_ion} union {log rho >= rho_ion}`, with
//! `T_ion >= 7.4` and `rho_ion >= 2.4` for every composition. So for
//! `log T < 7.3` and `log rho < 2.3` the distance exceeds the width, and the
//! shortcut returns what `get_skye_alfa` would. Elsewhere `get_skye_alfa` is
//! called.

use spyres_chem::composition::{get_composition_info_from_props, SpeciesProps};
use spyres_chem::NuclideCatalog;
use spyres_eos::{
    eos_dt_get_from_weights_with_tables, get_free_eos_alfa, get_skye_alfa,
    CmsTableSet, EosConfig, EosDtTableSet, EosEvalOutput, HelmTable, I_CHI_RHO,
    I_CHI_T, I_CP, I_ETA, I_FRAC_FREE_EOS, I_GAMMA1, I_GRAD_AD, I_LN_E,
    I_LN_FREE_E, I_LN_PGAS, I_LN_S,
};
use spyres_next_engine::error::MicroError;
use spyres_next_engine::micro::{
    BatchKey, BatchOutput, EosOut, Field, Provider, ProviderKind, ThermoBatch,
};
use spyres_next_num::{CostCounters, Exact, MathPolicy, WorkEvent};

use crate::table::{CombinedTable, TableOut, NQ, QUANTITIES};

const NAME: &str = "spyres-next-eos (eosDT, combined FreeEOS table)";
const LN10: f64 = spyres_const::LN10;
const CRAD: f64 = spyres_const::CRAD;
/// Strict bounds below which the `Skye` fraction is 1 (see module docs).
const SKYE_FREE_LOG_T: f64 = 7.3 - 1.0e-6;
const SKYE_FREE_LOG_RHO: f64 = 2.3 - 1.0e-6;

/// Which path evaluated a zone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Route {
    /// The combined `FreeEOS` table.
    Table,
    /// The frozen cascade.
    Frozen,
}

/// One zone's result: the frozen 26-channel layout, with the channels the
/// engine and the opacity read filled on the table route.
#[derive(Debug, Clone)]
pub struct ZoneEos {
    /// Values.
    pub res: [f64; spyres_eos::NUM_EOS_BASIC_RESULTS],
    /// Partials in `ln rho`.
    pub d_dlnd: [f64; spyres_eos::NUM_EOS_BASIC_RESULTS],
    /// Partials in `ln T`.
    pub d_dln_t: [f64; spyres_eos::NUM_EOS_BASIC_RESULTS],
    /// The path taken.
    pub route: Route,
}

impl ZoneEos {
    fn from_table(t: &TableOut) -> Self {
        let mut z = Self {
            res: [0.0; spyres_eos::NUM_EOS_BASIC_RESULTS],
            d_dlnd: [0.0; spyres_eos::NUM_EOS_BASIC_RESULTS],
            d_dln_t: [0.0; spyres_eos::NUM_EOS_BASIC_RESULTS],
            route: Route::Table,
        };
        for (q, &k) in QUANTITIES.iter().enumerate().take(NQ) {
            z.res[k] = t.val[q];
            z.d_dlnd[k] = t.d_lnd[q];
            z.d_dln_t[k] = t.d_lnt[q];
        }
        z.res[I_FRAC_FREE_EOS] = 1.0;
        z
    }

    /// Wraps a frozen cascade result.
    #[must_use]
    pub fn from_frozen(o: &EosEvalOutput) -> Self {
        Self {
            res: o.res,
            d_dlnd: o.d_dlnd,
            d_dln_t: o.d_dln_t,
            route: Route::Frozen,
        }
    }
}

/// The equation of state for one species list.
#[derive(Debug)]
pub struct FastEos {
    chem_id: Vec<usize>,
    props: SpeciesProps,
    azion: Vec<f64>,
    a_baryon: Vec<f64>,
    cfg: EosConfig,
    /// Whether the controls are the defaults the shortcuts assume.
    shortcuts: bool,
    ht: &'static HelmTable,
    dt: &'static EosDtTableSet,
    cms: &'static CmsTableSet,
    table: CombinedTable,
}

impl FastEos {
    /// An EOS for the species with frozen chemical ids `chem_id` and the
    /// default `eosDT` controls.
    ///
    /// # Errors
    ///
    /// [`MicroError::Oracle`] for an unknown species or a missing table.
    pub fn new(chem_id: Vec<usize>) -> Result<Self, MicroError> {
        Self::with_config(chem_id, EosConfig::default())
    }

    /// As [`FastEos::new`] with explicit controls. Controls other than the
    /// defaults run every zone through the frozen cascade.
    ///
    /// # Errors
    ///
    /// As [`FastEos::new`].
    pub fn with_config(
        chem_id: Vec<usize>,
        cfg: EosConfig,
    ) -> Result<Self, MicroError> {
        let err = |m: String| MicroError::Oracle {
            provider: NAME,
            message: m,
        };
        let cat = NuclideCatalog::builtin_ref();
        let props = SpeciesProps::from_catalog(cat, &chem_id)
            .map_err(|e| err(e.to_string()))?;
        let ht = HelmTable::builtin().map_err(|e| err(e.to_string()))?;
        let azion = props.z.clone();
        let a_baryon = props.a.clone();
        let shortcuts = cfg == EosConfig::default();
        let table = CombinedTable::free_eos(
            cfg.free_eos.use_linear_interp_for_x,
            cfg.free_eos.tiny_fuzz,
        );
        Ok(Self {
            chem_id,
            props,
            azion,
            a_baryon,
            cfg,
            shortcuts,
            ht,
            dt: EosDtTableSet::builtin(),
            cms: CmsTableSet::builtin(),
            table,
        })
    }

    /// Frozen chemical ids, in network order.
    #[must_use]
    pub fn chem_id(&self) -> &[usize] {
        &self.chem_id
    }

    /// The controls.
    #[must_use]
    pub fn cfg(&self) -> &EosConfig {
        &self.cfg
    }

    /// Evaluates one zone at `ln rho`, `ln T` with mass fractions `xa`
    /// (network order).
    ///
    /// # Errors
    ///
    /// [`MicroError::OutOfDomain`] for non-finite inputs (zone index
    /// `zone`), [`MicroError::Oracle`] where the frozen cascade fails.
    pub fn eval_zone(
        &self,
        ln_rho: f64,
        ln_t: f64,
        xa: &[f64],
        zone: usize,
    ) -> Result<ZoneEos, MicroError> {
        if !(ln_rho.is_finite() && ln_t.is_finite()) {
            return Err(MicroError::OutOfDomain {
                provider: NAME,
                zone,
            });
        }
        let log_rho = ln_rho / LN10;
        let log_t = ln_t / LN10;
        let comp = get_composition_info_from_props(&self.props, xa, true);
        if self.shortcuts && self.table_only(log_rho, log_t, &comp) {
            if let Ok(t) = self.table.eval(comp.xh, comp.xz, log_rho, log_t) {
                return Ok(ZoneEos::from_table(&t));
            }
        }
        let rho = Exact::exp(ln_rho);
        let t = Exact::exp(ln_t);
        let o = eos_dt_get_from_weights_with_tables(
            self.ht,
            self.dt,
            self.cms,
            comp.xh,
            comp.xz,
            rho,
            log_rho,
            t,
            log_t,
            comp.abar,
            comp.zbar,
            xa,
            &self.props.z_int,
            &self.azion,
            &self.props.w,
            &self.a_baryon,
            &self.cfg,
        )
        .map_err(|e| MicroError::Oracle {
            provider: NAME,
            message: e.to_string(),
        })?;
        Ok(ZoneEos::from_frozen(&o))
    }

    /// Whether the default blend gives the zone entirely to `FreeEOS`.
    fn table_only(
        &self,
        log_rho: f64,
        log_t: f64,
        comp: &spyres_chem::composition::CompositionResult,
    ) -> bool {
        let skye_one = (log_t < SKYE_FREE_LOG_T && log_rho < SKYE_FREE_LOG_RHO)
            || get_skye_alfa(self.ht, log_rho, log_t, comp.abar, comp.zbar)
                == (1.0, 0.0, 0.0);
        skye_one
            && get_free_eos_alfa(&self.cfg.free_eos, log_rho, log_t, comp.xz).0
                == 0.0
    }

    /// Evaluates the zones of `input`, one result per zone.
    ///
    /// # Errors
    ///
    /// As [`FastEos::eval_zone`].
    pub fn eval_zones(
        &self,
        input: &ThermoBatch,
    ) -> Result<Vec<ZoneEos>, MicroError> {
        let n = input.len();
        let ns = input.x.n_species();
        if ns != self.chem_id.len() {
            return Err(MicroError::Shape { provider: NAME });
        }
        let mut xa = vec![0.0; ns];
        let mut out = Vec::with_capacity(n);
        for k in 0..n {
            for (s, v) in xa.iter_mut().enumerate() {
                *v = input.x.get(s, k);
            }
            out.push(self.eval_zone(
                input.ln_rho[k],
                input.ln_t[k],
                &xa,
                input.first_zone + k,
            )?);
        }
        Ok(out)
    }
}

/// Writes one zone into `out` at `k` the way the frozen adapter does
/// (total pressure with radiation, `E` and `S` from their logarithms,
/// `delta = chi_T / chi_rho`).
#[allow(clippy::many_single_char_names)]
pub fn write_eos_out(out: &mut EosOut, k: usize, ln_t: f64, r: &ZoneEos) {
    let set = |f: &mut Field, v: f64, dr: f64, dt: f64| {
        f.val[k] = v;
        f.d_ln_rho[k] = dr;
        f.d_ln_t[k] = dt;
    };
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
}

/// `ln free_e` and `eta` with their partials, for the opacity.
#[must_use]
pub fn opacity_inputs(r: &ZoneEos) -> ([f64; 3], [f64; 3]) {
    (
        [
            r.res[I_LN_FREE_E],
            r.d_dlnd[I_LN_FREE_E],
            r.d_dln_t[I_LN_FREE_E],
        ],
        [r.res[I_ETA], r.d_dlnd[I_ETA], r.d_dln_t[I_ETA]],
    )
}

impl Provider<Exact> for FastEos {
    type Input = ThermoBatch;
    type Output = EosOut;
    type Hints = ();

    fn name(&self) -> &'static str {
        NAME
    }

    fn kind(&self) -> ProviderKind {
        ProviderKind::Native
    }

    fn eval_batch(
        &self,
        _key: BatchKey,
        input: &ThermoBatch,
        out: &mut EosOut,
        (): &mut (),
        work: &mut CostCounters,
    ) -> Result<(), MicroError> {
        input.check(NAME)?;
        let n = input.len();
        out.resize(n);
        let ns = input.x.n_species();
        if ns != self.chem_id.len() {
            return Err(MicroError::Shape { provider: NAME });
        }
        let mut xa = vec![0.0; ns];
        for k in 0..n {
            for (s, v) in xa.iter_mut().enumerate() {
                *v = input.x.get(s, k);
            }
            let r = self.eval_zone(
                input.ln_rho[k],
                input.ln_t[k],
                &xa,
                input.first_zone + k,
            )?;
            write_eos_out(out, k, input.ln_t[k], &r);
        }
        work.record(WorkEvent::ProviderZones, n as u64);
        Ok(())
    }
}
