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

use spyres_chem::composition::{
    get_composition_info_from_props, CompositionResult, SpeciesProps,
};
use spyres_chem::NuclideCatalog;
use spyres_eos::{
    blend_eos_results, eos_dt_get_component,
    eos_dt_get_from_weights_with_tables, get_free_eos_alfa,
    get_helm_for_eosdt_into, get_opal_scvh_alfa_and_partials, get_pc_alfa,
    get_skye_alfa, try_get_skye_alfa_simple, CmsTableSet, EosComponent,
    EosConfig, EosDtTableSet, EosEvalOutput, HelmTable, SkyeSolidMixingRule,
    I_CHI_RHO, I_CHI_T, I_CP, I_ETA, I_FRAC_FREE_EOS, I_FRAC_OPAL_SCVH,
    I_FRAC_SKYE, I_GAMMA1, I_GRAD_AD, I_LN_E, I_LN_FREE_E, I_LN_PGAS, I_LN_S,
    NUM_EOS_D_DXA_RESULTS,
};
use spyres_next_engine::error::MicroError;
use spyres_next_engine::micro::{
    BatchKey, BatchOutput, EosOut, Field, Provider, ProviderKind, ThermoBatch,
};
use spyres_next_num::{CostCounters, Exact, MathPolicy, WorkEvent};

use rayon::prelude::*;
use std::sync::LazyLock;

use crate::skye::{
    linear_ion_offset_from_za, skye_liquid_with_blur_and_select,
    skye_liquid_with_select, skye_mean_coupling_with_select,
    skye_phase_eval_with_select, SkyePhaseMode, SkyeResult, SolidConst,
    BLUR_GAMMA_HI,
};
use crate::store::StoreOptions;
use crate::table::{CombinedTable, Decline, TableOut, TableSource};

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
    /// `Skye` alone, liquid decided (solid derivatives skipped).
    Skye,
    /// `Skye` blended with the combined table.
    SkyeBlend,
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

pub use crate::table::TABLE_ABSENT_RESULTS;

impl ZoneEos {
    fn from_table(t: &TableOut) -> Self {
        let mut z = Self::from_frozen(&t.to_eos_eval_output(I_FRAC_FREE_EOS));
        z.route = Route::Table;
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

/// Applies the mass-additive `Skye` ionization offset (`#192`) to `I_LN_E`
/// and its `ln rho` / `ln T` derivatives (including the `I_FRAC_SKYE` blend
/// derivative on blended zones). `EosEvalOutput` carries no Helmholtz `F`
/// channel (`I_LN_FREE_E` is `ln Y_e^free`); all other channels are unchanged.
///
/// The offset is added **linearly** in specific energy,
/// `e_new = e0 + w * offset` (`w = I_FRAC_SKYE`), rather than blended in
/// `ln(e + offset)` (`exp((1 - w) ln e_other + w ln(e_skye + offset))`).
/// Linear addition preserves exact mass-additivity of `sum dm * e` when
/// merging or splitting cells at constant `w`, and avoids introducing a
/// `ln`-convexity shift across the `Skye` blend seam. Upstream MESA `26.4.1`
/// applies `compute_ion_offset` only inside `skye.f90:373` (not in `HELM`,
/// and commented out in `ideal.f90:192`).
///
/// **Note on `#192b` (`HELM` without offset):** when heavy-element mass
/// fraction `X_heavy = sum(X_i for A >= 28)` exceeds `0.5`, rule `#192b`
/// replaces the `FreeEOS` share (below `Skye`) with `(1 - g) * FreeEOS +
/// g * HELM` where `HELM` carries **no** ion offset. Adding `off_lin` to
/// `HELM` worsens the `Skye` border energy jump on real neutron-star
/// envelope profiles (`ns_env.mod` `max 4.307%` vs `3.186%` without offset,
/// `59/59` vs `6/59` cells `> 3%`; `mesa_0p01.mod` `max 3.002%` vs `1.134%`);
/// the remaining jump is constant per composition and small beside burning
/// energy (note for migration map entry).
#[inline]
fn apply_skye_ion_offset(z: &mut ZoneEos, offset: f64) {
    let w = z.res[I_FRAC_SKYE];
    if w > 0.0 && offset != 0.0 {
        let e0 = Exact::exp(z.res[I_LN_E]);
        let dw_dr = z.d_dlnd[I_FRAC_SKYE];
        let dw_dt = z.d_dln_t[I_FRAC_SKYE];
        let e_new = e0 + w * offset;
        z.res[I_LN_E] = Exact::ln(e_new);
        z.d_dlnd[I_LN_E] = (e0 * z.d_dlnd[I_LN_E] + dw_dr * offset) / e_new;
        z.d_dln_t[I_LN_E] = (e0 * z.d_dln_t[I_LN_E] + dw_dt * offset) / e_new;
    }
}

/// Threshold baryon number selecting heavy species (`A >= 28`) for `#192b`.
pub const HEAVY_A_MIN: f64 = 27.5;
/// Lower `X_heavy` edge of the `#192b` quintic `FreeEOS -> HELM` ramp.
pub const HEAVY_X_LO: f64 = 0.5;
/// Width of the `#192b` quintic ramp (`X_heavy = 0.5..=0.9`).
pub const HEAVY_X_WIDTH: f64 = 0.4;

/// Computes `(X_heavy, g)` for rule `#192b`: `X_heavy = sum(X_i for A >= 28)`,
/// and `g = u^3 * (10 - 15 u + 6 u^2)` with `u = clamp((X_heavy - 0.5)/0.4, 0, 1)`.
///
/// Exact `0.0` for `X_heavy <= 0.5` and exact `1.0` for `X_heavy >= 0.9`.
#[must_use]
#[inline]
pub fn heavy_helm_weight(xa: &[f64], a_baryon: &[f64]) -> (f64, f64) {
    let x_heavy: f64 = xa
        .iter()
        .zip(a_baryon)
        .filter(|(_, &a)| a >= HEAVY_A_MIN)
        .map(|(&x, _)| x)
        .sum();
    if x_heavy <= HEAVY_X_LO {
        return (x_heavy, 0.0);
    }
    if x_heavy >= HEAVY_X_LO + HEAVY_X_WIDTH {
        return (x_heavy, 1.0);
    }
    let u = (x_heavy - HEAVY_X_LO) / HEAVY_X_WIDTH;
    let g = u * u * u * (10.0 - 15.0 * u + 6.0 * u * u);
    (x_heavy, g)
}

/// Writes the analytic derivative `dg / dX_s` of [`heavy_helm_weight`] into
/// `out` (`30 u^2 (1 - u)^2 / 0.4` for species with `A >= 28` inside
/// `0.5 < X_heavy < 0.9`, and `0.0` otherwise).
pub fn heavy_helm_weight_d_dx(xa: &[f64], a_baryon: &[f64], out: &mut [f64]) {
    let x_heavy: f64 = xa
        .iter()
        .zip(a_baryon)
        .filter(|(_, &a)| a >= HEAVY_A_MIN)
        .map(|(&x, _)| x)
        .sum();
    let slope = if x_heavy > HEAVY_X_LO && x_heavy < HEAVY_X_LO + HEAVY_X_WIDTH
    {
        let u = (x_heavy - HEAVY_X_LO) / HEAVY_X_WIDTH;
        let om = 1.0 - u;
        30.0 * u * u * om * om / HEAVY_X_WIDTH
    } else {
        0.0
    };
    for ((dst, &a), _) in out.iter_mut().zip(a_baryon).zip(xa) {
        *dst = if a >= HEAVY_A_MIN { slope } else { 0.0 };
    }
}

/// Whether the fast paths serve `cfg`: the default controls, allowing
/// `use_pc`, `use_skye`, `log_rho1_pc_limit`, either `Skye` solid mixing
/// rule, `Skye`'s ion offsets on or off, `use_simple_skye_blends`,
/// `log_rho_min_for_any_skye`, `log_rho_min_for_all_skye`, and
/// `mass_fraction_limit_for_skye`. When `use_pc` is on and `log_rho`
/// approaches or enters the `PC` blend region, the fast paths delegate to the
/// frozen cascade with `cfg.pc` intact. Neither the `FreeEOS` nor the
/// `OPAL/SCVH` tables depend on any `Skye` or `PC` threshold.
/// Every `Skye` path of the engine takes the solid mixing rule (the solid
/// free energy's mixing term, `skye_coulomb_solid.f90:332-339`), the mass
/// fraction limit (`select`, `skye.rs:746`), and ion offsets
/// (`Skye_use_ion_offsets`, `skye.f90:272-276`) directly from `cfg.skye`.
fn shortcuts_hold(cfg: &EosConfig) -> bool {
    fast_eos_off_reason(cfg).is_none()
}

/// Describes why `cfg` disables the fast EOS tables (`FastEos::with_config`),
/// or `None` when the fast tables stay active. Mirrors [`shortcuts_hold`]:
/// `use_pc`, `use_skye`, `log_rho1_pc_limit`, `skye_solid_mixing_rule`,
/// `skye_use_ion_offsets`, `use_simple_skye_blends`,
/// `log_rho_min_for_any_skye`, `log_rho_min_for_all_skye`, and
/// `mass_fraction_limit_for_skye` are accepted by the fast paths; any other
/// difference from [`EosConfig::default`] sends every zone through the frozen
/// cascade.
#[must_use]
pub fn fast_eos_off_reason(cfg: &EosConfig) -> Option<String> {
    let mut d = EosConfig {
        use_pc: cfg.use_pc,
        use_skye: cfg.use_skye,
        ..EosConfig::default()
    };
    d.pc.log_rho1_pc_limit = cfg.pc.log_rho1_pc_limit;
    d.skye.skye_solid_mixing_rule = cfg.skye.skye_solid_mixing_rule;
    d.skye.skye_use_ion_offsets = cfg.skye.skye_use_ion_offsets;
    d.skye.use_simple_skye_blends = cfg.skye.use_simple_skye_blends;
    d.skye.log_rho_min_for_any_skye = cfg.skye.log_rho_min_for_any_skye;
    d.skye.log_rho_min_for_all_skye = cfg.skye.log_rho_min_for_all_skye;
    d.skye.mass_fraction_limit_for_skye = cfg.skye.mass_fraction_limit_for_skye;
    if *cfg == d {
        return None;
    }
    let f64_diff = |field: &str, val: f64, def: f64| -> Option<String> {
        if val == def {
            return None;
        }
        let sp = if (val - def).abs() < 1e-6 {
            " (MESA's default is single-precision; tables off for a ~1e-8 difference)"
        } else {
            ""
        };
        Some(format!(
            "fast EOS off: {field} = {val} differs from the tables' setting {def}{sp}"
        ))
    };
    for (field, val, def) in [
        (
            "logRho1_PC_limit",
            cfg.pc.log_rho1_pc_limit,
            d.pc.log_rho1_pc_limit,
        ),
        (
            "logRho2_PC_limit",
            cfg.pc.log_rho2_pc_limit,
            d.pc.log_rho2_pc_limit,
        ),
        (
            "logRho_min_for_any_Skye",
            cfg.skye.log_rho_min_for_any_skye,
            d.skye.log_rho_min_for_any_skye,
        ),
        (
            "logRho_min_for_all_Skye",
            cfg.skye.log_rho_min_for_all_skye,
            d.skye.log_rho_min_for_all_skye,
        ),
        (
            "mass_fraction_limit_for_Skye",
            cfg.skye.mass_fraction_limit_for_skye,
            d.skye.mass_fraction_limit_for_skye,
        ),
    ] {
        if let Some(msg) = f64_diff(field, val, def) {
            return Some(msg);
        }
    }
    if cfg.skye.use_simple_skye_blends != d.skye.use_simple_skye_blends {
        return Some(format!(
            "fast EOS off: use_simple_Skye_blends = {} differs from the tables' setting {}",
            cfg.skye.use_simple_skye_blends, d.skye.use_simple_skye_blends
        ));
    }
    if cfg.use_cms != d.use_cms {
        return Some(format!(
            "fast EOS off: use_CMS = {} differs from the tables' setting {}",
            cfg.use_cms, d.use_cms
        ));
    }
    if cfg.use_free_eos != d.use_free_eos {
        return Some(format!(
            "fast EOS off: use_FreeEOS = {} differs from the tables' setting {}",
            cfg.use_free_eos, d.use_free_eos
        ));
    }
    if cfg.use_opal_scvh != d.use_opal_scvh {
        return Some(format!(
            "fast EOS off: use_OPAL_SCVH = {} differs from the tables' setting {}",
            cfg.use_opal_scvh, d.use_opal_scvh
        ));
    }
    Some(
        "fast EOS off: EosConfig differs from the tables' default settings"
            .to_owned(),
    )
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
    /// The `HELM` grid bounds alone (no vertices), for the `Skye` blend
    /// fraction; `Skye` reads the table's tiles through
    /// [`crate::helm_store::ideal_ele_table`], and the frozen cascade loads
    /// the full table on first use by [`FastEos::ht`].
    ht_bounds: &'static HelmTable,
    dt: &'static EosDtTableSet,
    cms: &'static CmsTableSet,
    table: CombinedTable,
    opal_table: CombinedTable,
    solid: Vec<SolidConst>,
    compiled_skye: bool,
    phase_mode: SkyePhaseMode,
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

    /// Turns the compiled liquid `Skye` derivatives (#2225, idea 5) on or
    /// off; off keeps the `Skye` route bit-identical to the frozen engine.
    #[must_use]
    pub fn with_compiled_skye(mut self, on: bool) -> Self {
        self.compiled_skye = on;
        self
    }

    /// Selects the `Skye` phase-transition mode (default
    /// [`SkyePhaseMode::SmoothBlur`] with `blur_divisor = 100.0`).
    #[must_use]
    pub fn with_phase_mode(mut self, mode: SkyePhaseMode) -> Self {
        self.phase_mode = mode;
        self
    }

    /// Current `Skye` phase-transition mode.
    #[must_use]
    pub fn phase_mode(&self) -> SkyePhaseMode {
        self.phase_mode
    }

    /// Whether the fast EOS tables are active for this configuration.
    #[must_use]
    pub fn shortcuts_active(&self) -> bool {
        self.shortcuts
    }

    /// Why the fast EOS tables are disabled for this configuration, if they
    /// are.
    #[must_use]
    pub fn fast_eos_off_reason(&self) -> Option<String> {
        fast_eos_off_reason(&self.cfg)
    }

    /// Whether a non-default [`EosConfig`] bypasses `fast_cascade` while
    /// `use_skye` and [`SkyePhaseMode::SmoothBlur`] are active, falling back
    /// to the frozen cascade's unsmoothed `min(dF_liq, dF_sol)`.
    #[must_use]
    pub fn smooth_blur_bypassed(&self) -> bool {
        !self.shortcuts && self.cfg.use_skye && !self.phase_mode.is_standard()
    }

    /// As [`FastEos::new`] with explicit controls. Controls other than the
    /// defaults run every zone through the frozen cascade, except the
    /// `Skye` solid mixing rule and ion offsets, which the fast paths read
    /// ([`shortcuts_hold`]).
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
        let ht_bounds = helm_bounds();
        let azion = props.z.clone();
        let a_baryon = props.a.clone();
        let shortcuts = shortcuts_hold(&cfg);
        if !shortcuts
            && cfg.skye.skye_solid_mixing_rule == SkyeSolidMixingRule::Ogata
        {
            let why = fast_eos_off_reason(&cfg)
                .unwrap_or_else(|| "non-default EosConfig".to_owned());
            return Err(err(format!(
                "Skye_solid_mixing_rule='Ogata' cannot fall back to the frozen cascade so R_Z > 4 always uses PC (#2465); {why}"
            )));
        }
        let table = CombinedTable::free_eos(
            cfg.free_eos.use_linear_interp_for_x,
            cfg.free_eos.tiny_fuzz,
        );
        let opal_table = CombinedTable::opal_scvh(
            cfg.opal_scvh.use_linear_interp_for_x,
            cfg.opal_scvh.tiny_fuzz,
        );
        let solid = props
            .z
            .iter()
            .zip(&props.w)
            .map(|(&z, &w)| SolidConst::new(z, w))
            .collect();
        Ok(Self {
            compiled_skye: true,
            phase_mode: SkyePhaseMode::default(),
            solid,
            chem_id,
            props,
            azion,
            a_baryon,
            cfg,
            shortcuts,
            ht_bounds,
            dt: EosDtTableSet::builtin(),
            cms: CmsTableSet::builtin(),
            table,
            opal_table,
        })
    }

    /// This EOS with `Skye`'s ion offsets on or off
    /// (`Skye_use_ion_offsets`), keeping its other controls, phase mode and
    /// compiled derivatives; MESA's phase separation turns them off
    /// (`phase_separation.f90:110-111`).
    ///
    /// # Errors
    ///
    /// As [`FastEos::new`].
    pub fn with_ion_offsets(&self, on: bool) -> Result<Self, MicroError> {
        let mut cfg = self.cfg;
        cfg.skye.skye_use_ion_offsets = on;
        Ok(Self::with_config(self.chem_id.clone(), cfg)?
            .with_phase_mode(self.phase_mode)
            .with_compiled_skye(self.compiled_skye))
    }

    /// Replaces the `FreeEOS` table store options (the default comes from
    /// [`StoreOptions::from_env`]).
    #[must_use]
    pub fn with_store(mut self, opts: StoreOptions) -> Self {
        self.table = CombinedTable::free_eos_with_store(
            self.cfg.free_eos.use_linear_interp_for_x,
            self.cfg.free_eos.tiny_fuzz,
            opts.clone(),
        );
        self.opal_table = CombinedTable::opal_scvh_with_store(
            self.cfg.opal_scvh.use_linear_interp_for_x,
            self.cfg.opal_scvh.tiny_fuzz,
            opts,
        );
        self
    }

    /// The `FreeEOS` tables `(iz, ix)` that zones with mass fractions
    /// `xa` (one slice per zone, in this EOS's species order) read, with
    /// every hydrogen table of their metallicities
    /// ([`CombinedTable::tables_for`]), for opening them before a run's
    /// first step (`#2225`).
    #[must_use]
    pub fn tables_for<'a>(
        &self,
        xa: impl IntoIterator<Item = &'a [f64]>,
    ) -> Vec<(usize, usize)> {
        self.table.tables_for(xa.into_iter().map(|x| {
            let c = get_composition_info_from_props(&self.props, x, true);
            (c.xh, c.xz)
        }))
    }

    /// Opens `FreeEOS` table `(iz, ix)` from its store (or, with the store
    /// off, the frozen loader), failing instead of falling back
    /// ([`CombinedTable::open_strict`]).
    ///
    /// # Errors
    ///
    /// [`MicroError::Oracle`] naming the table and the file.
    pub fn open_table(&self, iz: usize, ix: usize) -> Result<(), MicroError> {
        self.table
            .open_strict(iz, ix)
            .map_err(|message| MicroError::Oracle {
                provider: NAME,
                message,
            })
    }

    /// How each `FreeEOS` table opened so far was served, for the run
    /// record: the store and how its source was checked, or the frozen
    /// loader.
    #[must_use]
    pub fn table_sources(&self) -> Vec<TableSource> {
        self.table.sources()
    }

    /// The full `HELM` table, loaded on first use (454 MB read).
    ///
    /// # Errors
    ///
    /// The frozen loader's error naming the table file.
    pub fn ht() -> Result<&'static HelmTable, spyres_eos::EosError> {
        static LOGGED: std::sync::Once = std::sync::Once::new();
        LOGGED.call_once(|| {
            crate::table::log_source("HELM table loaded".to_owned());
        });
        HelmTable::builtin()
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
    /// `zone`), [`MicroError::Oracle`] where the frozen cascade fails or a
    /// `FreeEOS` table the zone needs cannot be served by its store.
    pub fn eval_zone(
        &self,
        ln_rho: f64,
        ln_t: f64,
        xa: &[f64],
        zone: usize,
    ) -> Result<ZoneEos, MicroError> {
        self.eval_zone_inner(ln_rho, ln_t, xa, None, zone)
    }

    /// As [`FastEos::eval_zone`], pinning `Skye`'s active species selection
    /// to `xa_select` (`gate[j] > mass_fraction_limit_for_skye && xa[j] > 0.0`)
    /// so paired finite-difference states evaluate the exact same species set.
    ///
    /// # Errors
    ///
    /// As [`FastEos::eval_zone`].
    pub fn eval_zone_with_skye_select(
        &self,
        ln_rho: f64,
        ln_t: f64,
        xa: &[f64],
        xa_select: &[f64],
        zone: usize,
    ) -> Result<ZoneEos, MicroError> {
        self.eval_zone_inner(ln_rho, ln_t, xa, Some(xa_select), zone)
    }

    fn eval_zone_inner(
        &self,
        ln_rho: f64,
        ln_t: f64,
        xa: &[f64],
        xa_select: Option<&[f64]>,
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
        if self.cfg.skye.skye_use_ion_offsets {
            let (x_heavy, g) = heavy_helm_weight(xa, &self.a_baryon);
            if g > 0.0 {
                if let Some((z, _)) = self.eval_zone_heavy_helm(
                    ln_rho, log_rho, ln_t, log_t, xa, xa_select, &comp,
                    x_heavy, g, zone, false,
                )? {
                    return Ok(z);
                }
            }
        }
        let mut z = if self.shortcuts {
            self.fast_cascade(
                ln_rho, log_rho, ln_t, log_t, xa, xa_select, &comp,
            )
            .map_err(|message| MicroError::Oracle {
                provider: NAME,
                message,
            })?
        } else {
            None
        };
        if z.is_none() {
            FIRST_FROZEN.call_once(|| {
                crate::table::log_source(format!(
                    "frozen cascade first used at log T {log_t:.4}, log rho {log_rho:.4}"
                ));
            });
            let rho = Exact::exp(ln_rho);
            let t = Exact::exp(ln_t);
            let ht = Self::ht().map_err(|e| MicroError::Oracle {
                provider: NAME,
                message: e.to_string(),
            })?;
            // Evaluate the frozen cascade without MESA's `#192` ion offset and
            // apply the mass-additive offset once below (`#192`).
            let mut cfg_no_off = self.cfg;
            cfg_no_off.skye.skye_use_ion_offsets = false;
            let o = eos_dt_get_from_weights_with_tables(
                ht,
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
                &cfg_no_off,
            )
            .map_err(|e| MicroError::Oracle {
                provider: NAME,
                message: e.to_string(),
            })?;
            z = Some(ZoneEos::from_frozen(&o));
        }
        let mut z = z.expect("zone evaluated");
        if self.cfg.skye.skye_use_ion_offsets && z.res[I_FRAC_SKYE] > 0.0 {
            let offset = linear_ion_offset_from_za(
                xa,
                &self.props.z_int,
                &self.a_baryon,
            );
            apply_skye_ion_offset(&mut z, offset);
        }
        Ok(z)
    }

    /// Evaluates one zone returning both [`ZoneEos`] and the `d_dxa`
    /// (`NUM_EOS_D_DXA_RESULTS = 2`: `I_LN_PGAS`, `I_LN_E`) composition
    /// derivatives including the `#192b` ramp term
    /// `dg_dx[s] * (helm.res[ch] - free_eos.res[ch])` when `X_heavy > 0.5`.
    ///
    /// Exposed for finite-difference verification of the `#192b` blend.
    ///
    /// **Note:** `d_dxa[s][I_LN_E]` (`d ln E / dX`) is returned **without** the
    /// `#192` ion offset (`o.d_dxa` as returned by the component, including
    /// pure `Skye`). Any caller using it inside a solve must add
    /// `w * d(offset) / dX` scaled by `1 / e_new` (matching `e0 / e_new` on the
    /// existing `d ln E / dX` term) and verify against finite differences.
    ///
    /// # Errors
    ///
    /// As [`FastEos::eval_zone`].
    pub fn eval_zone_with_dxa(
        &self,
        ln_rho: f64,
        ln_t: f64,
        xa: &[f64],
        zone: usize,
    ) -> Result<(ZoneEos, Vec<[f64; NUM_EOS_D_DXA_RESULTS]>), MicroError> {
        if self.cfg.skye.skye_solid_mixing_rule == SkyeSolidMixingRule::Ogata {
            let why = fast_eos_off_reason(&self.cfg).unwrap_or_else(|| {
                "eval_zone_with_dxa delegates to the frozen cascade".to_owned()
            });
            return Err(MicroError::Oracle {
                provider: NAME,
                message: format!(
                    "Skye_solid_mixing_rule='Ogata' is refused in eval_zone_with_dxa so R_Z > 4 cannot silently use frozen Ogata (#2465); {why}"
                ),
            });
        }
        if !(ln_rho.is_finite() && ln_t.is_finite()) {
            return Err(MicroError::OutOfDomain {
                provider: NAME,
                zone,
            });
        }
        let log_rho = ln_rho / LN10;
        let log_t = ln_t / LN10;
        let comp = get_composition_info_from_props(&self.props, xa, true);
        if self.cfg.skye.skye_use_ion_offsets {
            let (x_heavy, g) = heavy_helm_weight(xa, &self.a_baryon);
            if g > 0.0 {
                if let Some((z, dxa)) = self.eval_zone_heavy_helm(
                    ln_rho, log_rho, ln_t, log_t, xa, None, &comp, x_heavy, g,
                    zone, true,
                )? {
                    return Ok((z, dxa));
                }
            }
        }
        let rho = Exact::exp(ln_rho);
        let t = Exact::exp(ln_t);
        let ht = Self::ht().map_err(|e| MicroError::Oracle {
            provider: NAME,
            message: e.to_string(),
        })?;
        let mut cfg_no_off = self.cfg;
        cfg_no_off.skye.skye_use_ion_offsets = false;
        let o = eos_dt_get_from_weights_with_tables(
            ht,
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
            &cfg_no_off,
        )
        .map_err(|e| MicroError::Oracle {
            provider: NAME,
            message: e.to_string(),
        })?;
        let mut z = ZoneEos::from_frozen(&o);
        if self.cfg.skye.skye_use_ion_offsets && z.res[I_FRAC_SKYE] > 0.0 {
            let offset = linear_ion_offset_from_za(
                xa,
                &self.props.z_int,
                &self.a_baryon,
            );
            apply_skye_ion_offset(&mut z, offset);
        }
        Ok((z, o.d_dxa))
    }

    /// Evaluates pure `HELM` without any ion offset and fails hard (never
    /// falling back to `FreeEOS_100z00x_CO`) if `HELM` skips, errors, or
    /// produces non-finite `I_LN_E` or `I_LN_PGAS`.
    #[allow(clippy::too_many_arguments)]
    fn eval_helm_checked(
        &self,
        ht: &HelmTable,
        rho: f64,
        log_rho: f64,
        t: f64,
        log_t: f64,
        xa: &[f64],
        comp: &CompositionResult,
        x_heavy: f64,
        zone: usize,
    ) -> Result<EosEvalOutput, MicroError> {
        let mut helm = EosEvalOutput::zeros(xa.len());
        let fail = |reason: String| MicroError::Oracle {
            provider: NAME,
            message: format!(
                "HELM failed at zone {zone} (rho={rho:.6e}, T={t:.6e}, \
                 X_heavy={x_heavy:.4}): {reason}"
            ),
        };
        let skip = get_helm_for_eosdt_into(
            ht,
            comp.xz,
            comp.abar,
            comp.zbar,
            rho,
            log_rho,
            t,
            log_t,
            xa,
            &self.props.z_int,
            &self.a_baryon,
            &self.cfg.helm,
            &mut helm,
        )
        .map_err(|e| fail(e.to_string()))?;
        if skip {
            return Err(fail("skipped (out of table)".to_owned()));
        }
        if !helm.res[I_LN_E].is_finite() || !helm.res[I_LN_PGAS].is_finite() {
            return Err(fail("non-finite lnE/lnP".to_owned()));
        }
        Ok(helm)
    }

    /// Computes `(a_skye, da_dlog_t, da_dlog_rho)` using either the simple
    /// rectangular blend (`try_get_skye_alfa_simple`, `blend_dt.rs:650`) or
    /// the default 8-vertex polygon (`get_skye_alfa`) with the exact polygon
    /// lower-bound shortcut.
    fn skye_alfa(
        &self,
        log_rho: f64,
        log_t: f64,
        comp: &CompositionResult,
    ) -> Result<(f64, f64, f64), String> {
        if !self.cfg.use_skye {
            return Ok((1.0, 0.0, 0.0));
        }
        if self.cfg.skye.use_simple_skye_blends {
            return try_get_skye_alfa_simple(&self.cfg.skye, log_rho, log_t)
                .map_err(|e| e.to_string());
        }
        if log_t < SKYE_FREE_LOG_T && log_rho < SKYE_FREE_LOG_RHO {
            return Ok((1.0, 0.0, 0.0));
        }
        Ok(get_skye_alfa(
            self.ht_bounds,
            log_rho,
            log_t,
            comp.abar,
            comp.zbar,
        ))
    }

    /// Lower `log_rho` edge at or above which `PC` may have `alfa < 1`.
    fn pc_handover_log_rho(&self) -> f64 {
        self.cfg
            .pc
            .log_rho2_pc_limit
            .min(self.cfg.pc.log_rho1_pc_limit)
            - 1.0e-6
    }

    /// Applies rule `#192b` when `skye_use_ion_offsets` is on and `g > 0`:
    /// replaces the `FreeEOS` share below `Skye` with
    /// `(1 - g) * FreeEOS + g * HELM` (`linear_blend = true`, no offset on
    /// `HELM`, `dg_dx * (helm.res - free_eos.res)` added to `d_dxa`).
    /// Returns `Ok(None)` when the zone has zero `FreeEOS` share (pure `Skye`
    /// or `a_free == 1.0`), leaving the existing path untouched.
    #[allow(
        clippy::too_many_arguments,
        clippy::float_cmp,
        clippy::too_many_lines,
        clippy::type_complexity
    )]
    fn eval_zone_heavy_helm(
        &self,
        ln_rho: f64,
        log_rho: f64,
        ln_t: f64,
        log_t: f64,
        xa: &[f64],
        xa_select: Option<&[f64]>,
        comp: &CompositionResult,
        x_heavy: f64,
        g: f64,
        zone: usize,
        need_dxa: bool,
    ) -> Result<Option<(ZoneEos, Vec<[f64; NUM_EOS_D_DXA_RESULTS]>)>, MicroError>
    {
        let (a_skye, da_skye_t, da_skye_r) = self
            .skye_alfa(log_rho, log_t, comp)
            .map_err(|message| MicroError::Oracle {
                provider: NAME,
                message,
            })?;
        if a_skye == 0.0 {
            return Ok(None);
        }
        let (a_free, dt_free, dr_free) = if self.cfg.use_free_eos {
            get_free_eos_alfa(&self.cfg.free_eos, log_rho, log_t, comp.xz)
        } else {
            (1.0, 0.0, 0.0)
        };
        if a_free == 1.0 {
            return Ok(None);
        }
        let rho = Exact::exp(ln_rho);
        let t = Exact::exp(ln_t);
        let ht = Self::ht().map_err(|e| MicroError::Oracle {
            provider: NAME,
            message: e.to_string(),
        })?;
        // Evaluate pure HELM first (no silent fallback on error/non-finite).
        let helm = self.eval_helm_checked(
            ht, rho, log_rho, t, log_t, xa, comp, x_heavy, zone,
        )?;
        let mut cfg_no_off = self.cfg;
        cfg_no_off.skye.skye_use_ion_offsets = false;
        let free_rep = if g == 1.0 {
            helm
        } else {
            let free_eos = eos_dt_get_component(
                ht,
                EosComponent::FreeEos,
                &self.chem_id,
                xa,
                Some(rho),
                Some(log_rho),
                Some(t),
                Some(log_t),
                &cfg_no_off,
            )
            .map_err(|e| MicroError::Oracle {
                provider: NAME,
                message: e.to_string(),
            })?;
            // Linear blend in `res`: `(1 - g) * FreeEOS + g * HELM`.
            let mut blended =
                blend_eos_results(1.0 - g, 0.0, 0.0, true, &free_eos, &helm);
            if need_dxa && g > 0.0 {
                let mut dg_dx = vec![0.0_f64; xa.len()];
                heavy_helm_weight_d_dx(xa, &self.a_baryon, &mut dg_dx);
                for (s, &dg) in dg_dx.iter().enumerate() {
                    if dg != 0.0 {
                        for ch in 0..NUM_EOS_D_DXA_RESULTS {
                            blended.d_dxa[s][ch] +=
                                dg * (helm.res[ch] - free_eos.res[ch]);
                        }
                    }
                }
            }
            blended
        };
        // Combine with levels below FreeEOS if `0 < a_free < 1`.
        let mut lower = if a_free == 0.0 {
            free_rep
        } else {
            let mut cfg_below = cfg_no_off;
            cfg_below.use_skye = false;
            cfg_below.use_pc = false;
            cfg_below.use_cms = false;
            cfg_below.use_free_eos = false;
            let below = eos_dt_get_from_weights_with_tables(
                ht,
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
                &cfg_below,
            )
            .map_err(|e| MicroError::Oracle {
                provider: NAME,
                message: e.to_string(),
            })?;
            blend_eos_results(
                a_free, dt_free, dr_free, false, &below, &free_rep,
            )
        };
        // Combine with PC if active in the PC blend region.
        if self.cfg.use_pc && log_rho >= self.pc_handover_log_rho() {
            let (a_pc, dt_pc, dr_pc) =
                get_pc_alfa(&self.cfg.pc, log_rho, log_t, comp.abar, comp.zbar);
            if a_pc < 1.0 {
                let pc = eos_dt_get_component(
                    ht,
                    EosComponent::Pc,
                    &self.chem_id,
                    xa,
                    Some(rho),
                    Some(log_rho),
                    Some(t),
                    Some(log_t),
                    &cfg_no_off,
                )
                .map_err(|e| MicroError::Oracle {
                    provider: NAME,
                    message: e.to_string(),
                })?;
                lower = if a_pc == 0.0 {
                    pc
                } else {
                    blend_eos_results(a_pc, dt_pc, dr_pc, false, &lower, &pc)
                };
            }
        }
        // Combine with Skye (un-offset) if in the Skye blend band.
        let out = if a_skye == 1.0 {
            lower
        } else {
            let mut sk = EosEvalOutput::zeros(xa.len());
            let mut skye_no_off = self.cfg.skye;
            skye_no_off.skye_use_ion_offsets = false;
            skye_phase_eval_with_select(
                &skye_no_off,
                ht,
                t,
                rho,
                comp.abar,
                comp.zbar,
                xa,
                xa_select,
                &self.props.z_int,
                &self.props.w,
                &self.a_baryon,
                self.phase_mode,
                &mut sk,
            )
            .map_err(|e| MicroError::Oracle {
                provider: NAME,
                message: e.to_string(),
            })?;
            blend_eos_results(a_skye, da_skye_t, da_skye_r, false, &lower, &sk)
        };
        let dxa = out.d_dxa.clone();
        let mut z = ZoneEos::from_frozen(&out);
        if a_skye < 1.0 {
            z.route = Route::SkyeBlend;
        }
        if self.cfg.skye.skye_use_ion_offsets && z.res[I_FRAC_SKYE] > 0.0 {
            let offset = linear_ion_offset_from_za(
                xa,
                &self.props.z_int,
                &self.a_baryon,
            );
            apply_skye_ion_offset(&mut z, offset);
        }
        Ok(Some((z, dxa)))
    }

    /// Evaluates the `FreeEOS` / `OPAL/SCVH` levels from tiled `SliceStore`
    /// files in exact frozen evaluation order (0 ULP), without loading frozen
    /// `BUILTIN_DT_TABLES` or `FastEos::ht()`.
    ///
    /// Returns `Ok(None)` when the point leaves the default `FreeEOS` /
    /// `OPAL/SCVH` regime (e.g., `Skye`, `HELM`, `Ideal`, non-default
    /// `EosConfig`, or a grid/bad decline). Store failures propagate as `Err`.
    ///
    /// # Errors
    /// A `FreeEOS` or `OPAL/SCVH` store cannot serve a required slice.
    pub fn eval_dt_exact(
        &self,
        log_rho: f64,
        log_t: f64,
        xh: f64,
        xz: f64,
    ) -> Result<Option<ZoneEos>, String> {
        if !self.shortcuts {
            return Ok(None);
        }
        if self.cfg.use_pc && log_rho >= self.pc_handover_log_rho() {
            return Ok(None);
        }
        if self.cfg.use_skye {
            let skye_free = if self.cfg.skye.use_simple_skye_blends {
                log_t < self.cfg.skye.log_t_min_for_any_skye
                    && log_rho < self.cfg.skye.log_rho_min_for_any_skye
            } else {
                log_t < SKYE_FREE_LOG_T && log_rho < SKYE_FREE_LOG_RHO
            };
            if !skye_free {
                return Ok(None);
            }
        }
        self.eval_dt_exact_lower(log_rho, log_t, xh, xz, true)
    }

    fn eval_dt_exact_lower(
        &self,
        log_rho: f64,
        log_t: f64,
        xh: f64,
        xz: f64,
        allow_pure_free_eos: bool,
    ) -> Result<Option<ZoneEos>, String> {
        let (a_free, dt_free, dr_free) = if self.cfg.use_free_eos {
            get_free_eos_alfa(&self.cfg.free_eos, log_rho, log_t, xz)
        } else {
            (1.0, 0.0, 0.0)
        };
        if a_free == 0.0 {
            if !allow_pure_free_eos {
                return Ok(None);
            }
            return match self.table.eval_exact(xh, xz, log_rho, log_t) {
                Ok(tb) => {
                    let mut z = ZoneEos::from_frozen(
                        &tb.to_eos_eval_output(I_FRAC_FREE_EOS),
                    );
                    z.route = Route::Table;
                    Ok(Some(z))
                }
                Err(Decline::Store(e)) => Err(e),
                Err(_) => Ok(None),
            };
        }
        if !(a_free > 0.0 && a_free <= 1.0) {
            return Ok(None);
        }
        let a_opal = if self.cfg.use_opal_scvh {
            match get_opal_scvh_alfa_and_partials(
                &self.cfg.opal_scvh,
                log_t,
                log_rho,
                xz,
            ) {
                Ok((a, _, _)) => a,
                Err(_) => return Ok(None),
            }
        } else {
            return Ok(None);
        };
        if a_opal != 0.0 {
            return Ok(None);
        }
        let opal_out = match self.opal_table.eval_exact(xh, xz, log_rho, log_t)
        {
            Ok(tb) => tb.to_eos_eval_output(I_FRAC_OPAL_SCVH),
            Err(Decline::Store(e)) => return Err(e),
            Err(_) => return Ok(None),
        };
        let out = if a_free == 1.0 {
            opal_out
        } else {
            let free_out = match self.table.eval_exact(xh, xz, log_rho, log_t) {
                Ok(tb) => tb.to_eos_eval_output(I_FRAC_FREE_EOS),
                Err(Decline::Store(e)) => return Err(e),
                Err(_) => return Ok(None),
            };
            blend_eos_results(
                a_free, dt_free, dr_free, false, &opal_out, &free_out,
            )
        };
        let mut z = ZoneEos::from_frozen(&out);
        z.route = Route::Table;
        Ok(Some(z))
    }

    /// The default blend's top levels (no `CMS`, `Skye`, no `PC`, then
    /// `FreeEOS` / `OPAL/SCVH`) on the fast paths; `None` sends the zone to
    /// the frozen cascade, and an error (a `FreeEOS` or `OPAL/SCVH` table its
    /// store cannot serve, [`crate::table::Decline::Store`]) stops the caller.
    #[allow(
        clippy::too_many_arguments,
        clippy::float_cmp,
        clippy::too_many_lines
    )]
    fn fast_cascade(
        &self,
        ln_rho: f64,
        log_rho: f64,
        ln_t: f64,
        log_t: f64,
        xa: &[f64],
        xa_select: Option<&[f64]>,
        comp: &CompositionResult,
    ) -> Result<Option<ZoneEos>, String> {
        if self.cfg.use_pc && log_rho >= self.pc_handover_log_rho() {
            let (a_pc, _, _) =
                get_pc_alfa(&self.cfg.pc, log_rho, log_t, comp.abar, comp.zbar);
            if a_pc < 1.0 {
                return Ok(None);
            }
        }
        let (a, da_dlog_t, da_dlog_rho) =
            self.skye_alfa(log_rho, log_t, comp)?;
        // `combine_for_eosdt` (`eosdt_eval.f90:1464-1581`): alfa = 1 skips
        // `Skye`, alfa = 0 skips the levels below it.
        let lower = || {
            if get_free_eos_alfa(&self.cfg.free_eos, log_rho, log_t, comp.xz).0
                != 0.0
            {
                return Ok(None);
            }
            match self.table.eval(comp.xh, comp.xz, log_rho, log_t) {
                Ok(tb) => Ok(Some(tb)),
                Err(Decline::Store(e)) => Err(e),
                Err(_) => Ok(None),
            }
        };
        if a == 1.0 {
            if let Some(tb) = lower()? {
                return Ok(Some(ZoneEos::from_table(&tb)));
            }
            return self
                .eval_dt_exact_lower(log_rho, log_t, comp.xh, comp.xz, false);
        }
        let mut sk = EosEvalOutput::zeros(0);
        let Ok(ht) = crate::helm_store::ideal_ele_table() else {
            return Ok(None);
        };
        // Evaluate `Skye` without ion offsets here; `eval_zone` applies the
        // mass-additive offset once at its single exit (`#192`).
        let mut skye_no_off = self.cfg.skye;
        skye_no_off.skye_use_ion_offsets = false;
        match self.phase_mode {
            SkyePhaseMode::Standard => {
                let r = skye_liquid_with_select(
                    &skye_no_off,
                    ht,
                    Exact::exp(ln_t),
                    Exact::exp(ln_rho),
                    comp.abar,
                    comp.zbar,
                    xa,
                    xa_select,
                    &self.props.z_int,
                    &self.props.w,
                    &self.a_baryon,
                    &self.solid,
                    self.compiled_skye,
                    &mut sk,
                );
                if !matches!(r, Ok(SkyeResult::Liquid)) {
                    if skye_no_off.skye_solid_mixing_rule
                        == SkyeSolidMixingRule::Ogata
                        || xa_select.is_some()
                    {
                        // Keep Ogata solid/melting zones in local `skye.rs`
                        // so R_Z > 4 always uses the PC fallback (#2465), and
                        // zones with a pinned species set, which the frozen
                        // `Skye` cannot honour (#2461).
                        skye_phase_eval_with_select(
                            &skye_no_off,
                            ht,
                            Exact::exp(ln_t),
                            Exact::exp(ln_rho),
                            comp.abar,
                            comp.zbar,
                            xa,
                            xa_select,
                            &self.props.z_int,
                            &self.props.w,
                            &self.a_baryon,
                            self.phase_mode,
                            &mut sk,
                        )
                        .map_err(|e| e.to_string())?;
                    } else {
                        return Ok(None);
                    }
                }
            }
            SkyePhaseMode::SmoothBlur { blur_divisor } => {
                // Fast liquid-only path outside `20 * blur`: avoids solid
                // order-3 derivatives and matches `Standard` bit-for-bit at
                // `blur_divisor == 100.0`. Not from the upper edge of the
                // melting band, where the solid is taken (#2341).
                let (t, rho) = (Exact::exp(ln_t), Exact::exp(ln_rho));
                let liquid_side = skye_mean_coupling_with_select(
                    &skye_no_off,
                    t,
                    rho,
                    comp.abar,
                    comp.zbar,
                    xa,
                    xa_select,
                    &self.props.z_int,
                    &self.props.w,
                    &self.a_baryon,
                )
                .is_some_and(|g| g < BLUR_GAMMA_HI.0);
                let r = if liquid_side {
                    skye_liquid_with_blur_and_select(
                        &skye_no_off,
                        ht,
                        t,
                        rho,
                        comp.abar,
                        comp.zbar,
                        xa,
                        xa_select,
                        &self.props.z_int,
                        &self.props.w,
                        &self.a_baryon,
                        &self.solid,
                        self.compiled_skye,
                        blur_divisor,
                        &mut sk,
                    )
                } else {
                    Ok(SkyeResult::Undecided)
                };
                if !matches!(r, Ok(SkyeResult::Liquid)) {
                    skye_phase_eval_with_select(
                        &skye_no_off,
                        ht,
                        t,
                        rho,
                        comp.abar,
                        comp.zbar,
                        xa,
                        xa_select,
                        &self.props.z_int,
                        &self.props.w,
                        &self.a_baryon,
                        self.phase_mode,
                        &mut sk,
                    )
                    .map_err(|e| e.to_string())?;
                }
            }
        }
        if a == 0.0 {
            let mut z = ZoneEos::from_frozen(&sk);
            z.route = Route::Skye;
            return Ok(Some(z));
        }
        if !(a > 0.0 && a < 1.0) {
            return Ok(None);
        }
        let lo = match lower()? {
            Some(tb) => {
                let tb = ZoneEos::from_table(&tb);
                EosEvalOutput {
                    res: tb.res,
                    d_dlnd: tb.d_dlnd,
                    d_dln_t: tb.d_dln_t,
                    d_dxa: Vec::new(),
                }
            }
            None if (self.phase_mode.is_standard()
                && skye_no_off.skye_solid_mixing_rule
                    != SkyeSolidMixingRule::Ogata)
                || (!self.cfg.skye.use_simple_skye_blends
                    && (sk.res[spyres_eos::I_PHASE] == 0.0
                        || sk.res[spyres_eos::I_PHASE] == 1.0)) =>
            {
                return Ok(None);
            }
            None => {
                // Keep the smoothed `Skye` evaluation and blend it against
                // the frozen lower cascade (`use_skye = false`) instead of
                // dropping back to frozen unsmoothed `min(dF_liq, dF_sol)`.
                let Ok(full) = Self::ht() else {
                    return Ok(None);
                };
                let mut lo_cfg = self.cfg;
                lo_cfg.use_skye = false;
                lo_cfg.skye.skye_use_ion_offsets = false;
                let mut lo = eos_dt_get_from_weights_with_tables(
                    full,
                    self.dt,
                    self.cms,
                    comp.xh,
                    comp.xz,
                    Exact::exp(ln_rho),
                    log_rho,
                    Exact::exp(ln_t),
                    log_t,
                    comp.abar,
                    comp.zbar,
                    xa,
                    &self.props.z_int,
                    &self.azion,
                    &self.props.w,
                    &self.a_baryon,
                    &lo_cfg,
                )
                .map_err(|e| e.to_string())?;
                lo.d_dxa.clear();
                lo
            }
        };
        sk.d_dxa.clear();
        let b = blend_eos_results(a, da_dlog_t, da_dlog_rho, false, &lo, &sk);
        let mut z = ZoneEos::from_frozen(&b);
        z.route = Route::SkyeBlend;
        Ok(Some(z))
    }

    /// Zones `start..end` of `input`, in order, on the calling thread: the
    /// per-chunk unit of [`FastEos::eval_zones`], public so that a caller
    /// can run chunks on its own thread pool. Each zone is evaluated on its
    /// own, so any split into chunks gives the same results.
    ///
    /// # Errors
    ///
    /// As [`FastEos::eval_zone`].
    ///
    /// # Panics
    ///
    /// When `start..end` is not within `input`.
    pub fn eval_range(
        &self,
        input: &ThermoBatch,
        start: usize,
        end: usize,
    ) -> Result<Vec<ZoneEos>, MicroError> {
        let mut xa = vec![0.0; input.x.n_species()];
        let mut out = Vec::with_capacity(end - start);
        for k in start..end {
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

    /// Evaluates the zones of `input`, one result per zone, over the rayon
    /// thread pool in chunks of [`CHUNK`] zones. Each zone is evaluated on
    /// its own, so the result does not depend on the thread count.
    ///
    /// # Errors
    ///
    /// As [`FastEos::eval_zone`], and [`MicroError::Shape`] for a species
    /// count other than the network's.
    pub fn eval_zones(
        &self,
        input: &ThermoBatch,
    ) -> Result<Vec<ZoneEos>, MicroError> {
        let n = input.len();
        let ns = input.x.n_species();
        if ns != self.chem_id.len() {
            return Err(MicroError::Shape { provider: NAME });
        }
        let chunks: Vec<Result<Vec<ZoneEos>, MicroError>> = (0..n)
            .step_by(CHUNK)
            .collect::<Vec<_>>()
            .into_par_iter()
            .map(|start| self.eval_range(input, start, (start + CHUNK).min(n)))
            .collect();
        let mut out = Vec::with_capacity(n);
        for c in chunks {
            out.extend(c?);
        }
        Ok(out)
    }
}

/// Zones per parallel work item.
pub const CHUNK: usize = 64;

fn fields_mut(o: &mut EosOut) -> [&mut Field; 9] {
    [
        &mut o.ln_p,
        &mut o.e,
        &mut o.s,
        &mut o.grad_ad,
        &mut o.cp,
        &mut o.gamma1,
        &mut o.chi_rho,
        &mut o.chi_t,
        &mut o.delta,
    ]
}

/// `ln(a_rad / 3)`.
static LN_CRAD_THIRD: LazyLock<f64> = LazyLock::new(|| Exact::ln(CRAD / 3.0));

/// Writes one zone into `out` at `k`: the frozen adapter's quantities
/// (total pressure with radiation, `E` and `S` from their logarithms,
/// `delta = chi_T / chi_rho`), with the total pressure formed with fewer
/// transcendental calls (the same value to rounding).
#[allow(clippy::many_single_char_names)]
pub fn write_eos_out(out: &mut EosOut, k: usize, ln_t: f64, r: &ZoneEos) {
    let set = |f: &mut Field, v: f64, dr: f64, dt: f64| {
        f.val[k] = v;
        f.d_ln_rho[k] = dr;
        f.d_ln_t[k] = dt;
    };
    // `P = Pgas + Prad` through `r = Prad / Pgas` (two transcendental calls
    // in place of three, the same value to rounding).
    let ln_pgas = r.res[I_LN_PGAS];
    let ratio = Exact::exp(4.0 * ln_t - ln_pgas + *LN_CRAD_THIRD);
    let one_r = 1.0 + ratio;
    let fg = 1.0 / one_r;
    set(
        &mut out.ln_p,
        ln_pgas + spyres_math::log1p(ratio),
        fg * r.d_dlnd[I_LN_PGAS],
        fg * r.d_dln_t[I_LN_PGAS] + 4.0 * ratio * fg,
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
        // Chunks of zones over the rayon pool, each written to its own
        // output and copied back in zone order: no result depends on the
        // thread count.
        let parts: Vec<Result<(usize, EosOut), MicroError>> = (0..n)
            .step_by(CHUNK)
            .collect::<Vec<_>>()
            .into_par_iter()
            .map(|start| {
                let end = (start + CHUNK).min(n);
                let zones = self.eval_range(input, start, end)?;
                let mut local = EosOut::default();
                local.resize(end - start);
                for (j, r) in zones.iter().enumerate() {
                    write_eos_out(&mut local, j, input.ln_t[start + j], r);
                }
                Ok((start, local))
            })
            .collect();
        for part in parts {
            let (start, local) = part?;
            for (dst, src) in
                fields_mut(out).into_iter().zip(fields_mut(&mut { local }))
            {
                let len = src.val.len();
                dst.val[start..start + len].copy_from_slice(&src.val);
                dst.d_ln_rho[start..start + len].copy_from_slice(&src.d_ln_rho);
                dst.d_ln_t[start..start + len].copy_from_slice(&src.d_ln_t);
            }
        }
        work.record(WorkEvent::ProviderZones, n as u64);
        Ok(())
    }
}

/// Set when the first zone goes to the frozen cascade.
static FIRST_FROZEN: std::sync::Once = std::sync::Once::new();

/// A `HELM` table with the frozen grid bounds and no vertices: the blend
/// fraction reads only `logdlo`, `logdhi`, `logtlo` and `logthi`.
fn helm_bounds() -> &'static HelmTable {
    crate::helm_store::grid()
}
