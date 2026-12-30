// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's predictive mixing (`star/private/predictive_mix.f90`, `#2225`,
//! P3b): at each matching convective boundary the mixed zone grows cell by
//! cell, each trial mixing the zone to its mean composition plus one step
//! of burning at the start-of-step rates and re-evaluating the face
//! coefficients with the Schwarzschild criterion, until the growing face
//! stops convecting, an inner face comes too close to splitting, or (after
//! the Ledoux extension) a reversal or ingestion limit is met; then it
//! backs off by one cell and writes the coefficients of the last trial
//! into the [`MixTable`].
//!
//! The search is MESA's (`add_predictive_mixing` and
//! `do_predictive_mixing`, `:35-630`) and independent of how a trial's
//! coefficients are made: those come from a [`TrialMix`] (EOS at fixed
//! `P_gas` and `T`, opacity and MLT of the mixed composition,
//! `eval_mixing_coeffs`, `:670-859`), so the search can be checked with
//! the frozen engine's microphysics and run with this crate's.

use std::cell::RefCell;

use crate::mixinfo::{find0, ConvBoundaries, MixTable};
use crate::mlt::MixClass;
use crate::overshoot::{BdyLoc, ZoneType};

/// MESA's `NUM_PREDICTIVE_PARAM_SETS` (`star_data/public/
/// star_data_def.inc:379`).
pub const MAX_SETS: usize = 16;

/// `predictive_zone_loc` (`'core'`, `'shell'`, `'surf'`, `'any'`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PredZoneLoc {
    /// `'core'`: the innermost zone of a model without a central hole.
    Core,
    /// `'shell'`: neither core nor surface zone.
    Shell,
    /// `'surf'`: the zone that reaches the surface.
    Surf,
    /// `'any'`.
    Any,
}

/// One predictive mixing parameter set (`predictive_*(j)` with
/// `predictive_mix(j) = .true.`; MESA's defaults
/// `star/defaults/controls.defaults:2877-2986`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PredictiveSet {
    /// `predictive_zone_type`.
    pub zone_type: ZoneType,
    /// `predictive_zone_loc`.
    pub zone_loc: PredZoneLoc,
    /// `predictive_bdy_loc`.
    pub bdy_loc: BdyLoc,
    /// `predictive_bdy_q_min` (default 0).
    pub bdy_q_min: f64,
    /// `predictive_bdy_q_max` (default 1).
    pub bdy_q_max: f64,
    /// `predictive_superad_thresh` (default 0; negative values act as 0).
    pub superad_thresh: f64,
    /// `predictive_avoid_reversal`: the species index (state order) whose
    /// burning trend must not reverse (`None`: `''`, MESA's default).
    pub avoid_reversal: Option<usize>,
    /// `predictive_limit_ingestion` and `predictive_ingestion_factor`:
    /// the species index whose ingested mass is limited, and the factor
    /// (`None`: `''`, MESA's default).
    pub limit_ingestion: Option<(usize, f64)>,
}

impl PredictiveSet {
    /// Whether the set can act at the top of a hydrogen core, where
    /// [`crate::edge`] replaces it.
    #[must_use]
    pub fn reaches_hydrogen_core(&self) -> bool {
        !matches!(self.zone_type, ZoneType::BurnHe | ZoneType::BurnZ)
            && matches!(self.zone_loc, PredZoneLoc::Core | PredZoneLoc::Any)
            && self.bdy_loc != BdyLoc::Bottom
    }

    /// A set from MESA's words for `predictive_zone_type`,
    /// `predictive_zone_loc` and `predictive_bdy_loc`
    /// (`predictive_mix.f90:85-140`), with MESA's defaults for the rest.
    ///
    /// # Errors
    ///
    /// On a word MESA does not know (MESA stops there too).
    pub fn from_words(
        zone_type: &str,
        zone_loc: &str,
        bdy_loc: &str,
    ) -> Result<Self, String> {
        let zone_type = match zone_type {
            "burn_H" => ZoneType::BurnH,
            "burn_He" => ZoneType::BurnHe,
            "burn_Z" => ZoneType::BurnZ,
            "nonburn" => ZoneType::Nonburn,
            "any" => ZoneType::Any,
            w => return Err(format!("predictive_zone_type '{w}'")),
        };
        let zone_loc = match zone_loc {
            "core" => PredZoneLoc::Core,
            "shell" => PredZoneLoc::Shell,
            "surf" => PredZoneLoc::Surf,
            "any" => PredZoneLoc::Any,
            w => return Err(format!("predictive_zone_loc '{w}'")),
        };
        let bdy_loc = match bdy_loc {
            "bottom" => BdyLoc::Bottom,
            "top" => BdyLoc::Top,
            "any" => BdyLoc::Any,
            w => return Err(format!("predictive_bdy_loc '{w}'")),
        };
        Ok(Self::new(zone_type, zone_loc, bdy_loc))
    }

    /// A set with MESA's defaults for the optional controls.
    #[must_use]
    pub const fn new(
        zone_type: ZoneType,
        zone_loc: PredZoneLoc,
        bdy_loc: BdyLoc,
    ) -> Self {
        Self {
            zone_type,
            zone_loc,
            bdy_loc,
            bdy_q_min: 0.0,
            bdy_q_max: 1.0,
            superad_thresh: 0.0,
            avoid_reversal: None,
            limit_ingestion: None,
        }
    }
}

/// MESA's predictive mixing settings: the sets with `predictive_mix(j)`
/// true, in order (empty: off, MESA's default).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Predictive {
    /// The sets; the first that matches a boundary is used there.
    pub sets: Vec<PredictiveSet>,
    /// Species named by the case and not yet looked up: each sets its
    /// set's index when the run's network is known ([`Self::resolve`]).
    pub by_name: Vec<NamedSpecies>,
}

/// What a species named by a predictive set is for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SpeciesRole {
    /// `predictive_avoid_reversal`.
    AvoidReversal,
    /// `predictive_limit_ingestion`, with `predictive_ingestion_factor`.
    LimitIngestion(f64),
}

/// A species named by set `set` (index into [`Predictive::sets`]).
#[derive(Debug, Clone, PartialEq)]
pub struct NamedSpecies {
    /// Index of the set.
    pub set: usize,
    /// The species name, as the network spells it.
    pub name: String,
    /// What the set uses it for.
    pub role: SpeciesRole,
}

impl Predictive {
    /// The rule a new SPYRES setup gets when it names none (`#2225`): one
    /// set at the top of a convective core of any burning type, with
    /// MESA's default thresholds. On `1.3M_ms_high_Z` over 20 meshes it
    /// cut the scatter of the age at Xc 1e-3 from 2.5 to 0.7 Myr and moved
    /// the means by under 0.2 % against plain Schwarzschild, at 2 to 3.5 %
    /// of a `16M_predictive_mix` step. Converted MESA setups keep MESA's
    /// default (no set), written out by the case reader.
    #[must_use]
    pub fn new_setup_default() -> Self {
        Self {
            sets: vec![PredictiveSet::new(
                ZoneType::Any,
                PredZoneLoc::Core,
                BdyLoc::Top,
            )],
            by_name: Vec::new(),
        }
    }

    /// The settings with every named species looked up in `names`, the
    /// run's species in state order, as MESA looks them up in the run's
    /// network when the search runs (`predictive_mix.f90:254-277`).
    ///
    /// # Errors
    ///
    /// When a named species is not in `names` (louder than MESA, which
    /// stops on a name that is no nuclide and skips the check for a
    /// nuclide outside the network, `net_iso = 0`), or names a set that
    /// does not exist.
    pub fn resolve(&self, names: &[String]) -> Result<Self, String> {
        let mut out = self.clone();
        for n in &self.by_name {
            let i =
                names.iter().position(|s| *s == n.name).ok_or_else(|| {
                    format!(
                        "predictive mixing set {}: species '{}' is not in the \
                     network ({names:?})",
                        n.set + 1,
                        n.name
                    )
                })?;
            let set = out.sets.get_mut(n.set).ok_or_else(|| {
                format!("predictive mixing: no set {}", n.set + 1)
            })?;
            match n.role {
                SpeciesRole::AvoidReversal => set.avoid_reversal = Some(i),
                SpeciesRole::LimitIngestion(f) => {
                    set.limit_ingestion = Some((i, f));
                }
            }
        }
        out.by_name.clear();
        Ok(out)
    }

    /// Whether any set is on.
    #[must_use]
    pub fn is_on(&self) -> bool {
        !self.sets.is_empty()
    }

    /// Checks the number of sets.
    ///
    /// # Errors
    ///
    /// With more than [`MAX_SETS`] sets.
    pub fn check(&self) -> Result<(), String> {
        if self.sets.len() > MAX_SETS {
            return Err(format!(
                "{} predictive mixing sets; MESA has {MAX_SETS}",
                self.sets.len()
            ));
        }
        Ok(())
    }
}

/// Burning rates `dX/dt` of the start state (s^-1), cell-major
/// (`[k * species + l]`): given for every cell, or computed for a cell
/// the first time the search reads it.
#[derive(Debug, Clone, Copy)]
pub enum Rates<'a> {
    /// Every cell's rates.
    Given(&'a [f64]),
    /// Rates computed on first use.
    Lazy(&'a dyn ReadRates),
}

/// Rates that fill in the cells a reader asks for.
pub trait ReadRates: std::fmt::Debug {
    /// Runs `f` on the cell-major rates with cells `k_top..=k_bot` filled
    /// in.
    ///
    /// # Errors
    ///
    /// When a cell's rates cannot be computed.
    fn read(
        &self,
        k_top: usize,
        k_bot: usize,
        f: &mut dyn FnMut(&[f64]),
    ) -> Result<(), String>;
}

/// Writes one cell's rates (cell index, output of `species` entries).
type RateEval<'a> =
    Box<dyn FnMut(usize, &mut [f64]) -> Result<(), String> + 'a>;

/// A cell's rates computed when the search first reads them, by `eval`
/// (cell index, output of `species` entries). A cell whose rates fail is
/// reported when the search first reads it, and not at all if the search
/// never reaches it (whole-model rates report it before the search).
pub struct LazyRates<'a> {
    eval: RefCell<RateEval<'a>>,
    species: usize,
    cache: RefCell<(Vec<f64>, Vec<bool>)>,
}

impl std::fmt::Debug for LazyRates<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let n = self.cache.borrow().1.iter().filter(|d| **d).count();
        write!(
            f,
            "LazyRates {{ species: {}, cells done: {n} }}",
            self.species
        )
    }
}

impl<'a> LazyRates<'a> {
    /// Rates of `nz` cells of `species` species, each by `eval` when
    /// first read.
    pub fn new(
        nz: usize,
        species: usize,
        eval: impl FnMut(usize, &mut [f64]) -> Result<(), String> + 'a,
    ) -> Self {
        Self {
            eval: RefCell::new(Box::new(eval)),
            species,
            cache: RefCell::new((vec![0.0; nz * species], vec![false; nz])),
        }
    }

    /// Number of cells computed so far.
    #[must_use]
    pub fn computed(&self) -> usize {
        self.cache.borrow().1.iter().filter(|d| **d).count()
    }
}

impl ReadRates for LazyRates<'_> {
    fn read(
        &self,
        k_top: usize,
        k_bot: usize,
        f: &mut dyn FnMut(&[f64]),
    ) -> Result<(), String> {
        let sp = self.species;
        let mut c = self.cache.borrow_mut();
        let (rates, done) = &mut *c;
        let mut eval = self.eval.borrow_mut();
        for k in k_top..=k_bot {
            if !done[k] {
                eval(k, &mut rates[k * sp..(k + 1) * sp])?;
                done[k] = true;
            }
        }
        f(rates);
        Ok(())
    }
}

impl Rates<'_> {
    /// Runs `f` on the rates with cells `k_top..=k_bot` filled in.
    fn read(
        &self,
        k_top: usize,
        k_bot: usize,
        f: &mut dyn FnMut(&[f64]),
    ) -> Result<(), String> {
        match self {
            Rates::Given(r) => {
                f(r);
                Ok(())
            }
            Rates::Lazy(l) => l.read(k_top, k_bot, f),
        }
    }
}

/// The cell data the search reads besides the [`MixTable`] (all at the
/// try's start state, zone 0 at the surface).
#[derive(Debug, Clone, Copy)]
pub struct PredictiveCells<'a> {
    /// Cell masses (g).
    pub dm: &'a [f64],
    /// Mass fractions, cell-major (`xa[k * species + l]`).
    pub xa: &'a [f64],
    /// Burning rates `dX/dt` of the start state (s^-1), cell-major.
    pub dxdt_nuc: Rates<'a>,
    /// Number of species.
    pub species: usize,
    /// The try's step (s).
    pub dt: f64,
    /// Cell temperatures (K), for the ingestion limit.
    pub t: &'a [f64],
    /// Face luminosities (erg s^-1), for the ingestion limit.
    pub lum: &'a [f64],
    /// Whether the Ledoux criterion is in use (`use_Ledoux_criterion`):
    /// the search starts in the Ledoux extension.
    pub ledoux: bool,
}

/// Coefficients of a trial at faces `k_top + 1 ..= k_bot` (entries outside
/// that range unused): `D` (cm^2 s^-1), convective velocity (cm s^-1),
/// `grad_ad` and `grad_rad` at the face.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TrialFaces {
    /// `D`.
    pub d: Vec<f64>,
    /// Convective velocity.
    pub vc: Vec<f64>,
    /// `grad_ad` at the face.
    pub grada: Vec<f64>,
    /// `grad_rad`.
    pub gradr: Vec<f64>,
}

impl TrialFaces {
    /// Zeroed arrays for `nz` faces.
    #[must_use]
    pub fn new(nz: usize) -> Self {
        Self {
            d: vec![0.0; nz],
            vc: vec![0.0; nz],
            grada: vec![0.0; nz],
            gradr: vec![0.0; nz],
        }
    }
}

/// A maker of trial coefficients (MESA's `eval_mixing_coeffs`): cells
/// `k_top..=k_bot` at composition `xa` (EOS at their `P_gas` and `T`),
/// MLT at faces `k_top + 1 ..= k_bot` with the composition term zero.
///
/// A trial is made in two steps (`#2225`): [`TrialMix::begin`] fixes the
/// cells and the composition, and [`TrialMix::need`] forms the faces the
/// search is about to read, evaluating only the cells those faces need
/// (a face `k` needs cells `k - 1` and `k`), each at most once per trial.
/// A cell's result depends only on its own inputs and `xa`, so the faces
/// formed do not depend on which others were formed. The search calls
/// them through [`begin_trial`] and [`need_faces`], which set the trial's
/// faces to `NaN` at the start and check (in debug builds) that none is
/// left `NaN` where they are read; the reads of each `need` are listed at
/// its call in [`do_predictive_mixing`].
///
/// Departure from MESA, which evaluates every cell of the trial: a
/// failure of the microphysics in a cell whose faces the search never
/// reads no longer ends the step (`#2225`).
pub trait TrialMix {
    /// Starts a trial of cells `k_top..=k_bot` at composition `xa`; forms
    /// nothing.
    ///
    /// # Errors
    ///
    /// When the trial cannot be set up.
    fn begin(
        &mut self,
        k_top: usize,
        k_bot: usize,
        xa: &[f64],
    ) -> Result<(), String>;

    /// Fills `out` at the faces `faces` (within `k_top + 1 ..= k_bot` of
    /// the trial begun last), evaluating the cells they need that this
    /// trial has not evaluated yet.
    ///
    /// # Errors
    ///
    /// On a failure of the microphysics in one of those cells (it ends the
    /// step, as in MESA).
    fn need(
        &mut self,
        faces: std::ops::RangeInclusive<usize>,
        out: &mut TrialFaces,
    ) -> Result<(), String>;
}

/// Starts a trial: sets the faces `k_top + 1 ..= k_bot` of `f` to `NaN`
/// (so that a read without its [`need_faces`] fails every comparison and
/// is caught by the check there) and calls [`TrialMix::begin`].
///
/// # Errors
///
/// As [`TrialMix::begin`].
pub fn begin_trial(
    trial: &mut dyn TrialMix,
    f: &mut TrialFaces,
    k_top: usize,
    k_bot: usize,
    xa: &[f64],
) -> Result<(), String> {
    for k in k_top + 1..=k_bot {
        f.d[k] = f64::NAN;
        f.vc[k] = f64::NAN;
        f.grada[k] = f64::NAN;
        f.gradr[k] = f64::NAN;
    }
    trial.begin(k_top, k_bot, xa)
}

/// Forms the faces `faces` of the current trial (see [`TrialMix::need`]);
/// in debug builds, asserts that none of them is left `NaN` (`D` and the
/// velocity may be zero, never `NaN`, once formed).
///
/// # Errors
///
/// As [`TrialMix::need`].
///
/// # Panics
///
/// In debug builds, when the trial left one of the faces `NaN`.
pub fn need_faces(
    trial: &mut dyn TrialMix,
    f: &mut TrialFaces,
    faces: std::ops::RangeInclusive<usize>,
) -> Result<(), String> {
    trial.need(faces.clone(), f)?;
    if cfg!(debug_assertions) {
        for k in faces {
            assert!(
                !(f.d[k].is_nan()
                    || f.vc[k].is_nan()
                    || f.grada[k].is_nan()
                    || f.gradr[k].is_nan()),
                "predictive trial: face {k} not formed by need"
            );
        }
    }
    Ok(())
}

/// Why a search stopped (`do_predictive_mixing`, `:378-430`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Exit {
    /// The mixed zone reached the surface or the centre.
    OutOfBounds,
    /// `predictive_avoid_reversal`.
    Reversal,
    /// `predictive_limit_ingestion`.
    Ingestion,
    /// The growing face stopped convecting.
    NonConvective,
    /// An inner face came within `superad_thresh` of splitting.
    Split,
}

/// The outcome of the search at one boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Outcome {
    /// Index of the boundary (innermost first).
    pub boundary: usize,
    /// Index of the set used.
    pub set: usize,
    /// Why the search stopped.
    pub exit: Exit,
    /// Top and bottom cells of the mixed zone after the back-off.
    pub zone: (usize, usize),
    /// Faces made convective.
    pub faces: usize,
}

/// MESA's `add_predictive_mixing` (`:35-193`) on the table `t` with the
/// boundaries `b` (from [`MixTable::locate_convection_boundaries`]).
///
/// # Errors
///
/// On a failed trial, MESA's inconsistencies (a double top or bottom
/// boundary, overlapping predictions, a bad `cz_bdy_dq`) or a non-finite
/// `D`.
pub fn add_predictive_mixing(
    t: &mut MixTable,
    b: &ConvBoundaries,
    p: &Predictive,
    cells: &PredictiveCells,
    trial: &mut dyn TrialMix,
) -> Result<Vec<Outcome>, String> {
    add_from(t, b, p, cells, trial, 0, None)
}

/// [`add_predictive_mixing`], recording runtime receipts for
/// `predictive_superad_thresh` inside [`do_predictive_mixing`].
///
/// # Errors
///
/// As [`add_predictive_mixing`].
pub fn add_predictive_mixing_with_receipts(
    t: &mut MixTable,
    b: &ConvBoundaries,
    p: &Predictive,
    cells: &PredictiveCells,
    trial: &mut dyn TrialMix,
    receipts: Option<&crate::receipts::ReceiptHandle>,
) -> Result<Vec<Outcome>, String> {
    add_from(t, b, p, cells, trial, 0, receipts)
}

/// [`add_predictive_mixing`] at every boundary but the top of the central
/// zone, whose edge [`crate::edge`] finds.
///
/// # Errors
///
/// As [`add_predictive_mixing`].
pub fn add_predictive_mixing_outside_core(
    t: &mut MixTable,
    b: &ConvBoundaries,
    p: &Predictive,
    cells: &PredictiveCells,
    trial: &mut dyn TrialMix,
) -> Result<Vec<Outcome>, String> {
    #[allow(clippy::float_cmp)]
    let core = !b.is_empty() && b.top[0] && t.r_center == 0.0;
    add_from(t, b, p, cells, trial, usize::from(core), None)
}

/// [`add_predictive_mixing_outside_core`], recording runtime receipts for
/// `predictive_superad_thresh` inside [`do_predictive_mixing`].
///
/// # Errors
///
/// As [`add_predictive_mixing`].
pub fn add_predictive_mixing_outside_core_with_receipts(
    t: &mut MixTable,
    b: &ConvBoundaries,
    p: &Predictive,
    cells: &PredictiveCells,
    trial: &mut dyn TrialMix,
    receipts: Option<&crate::receipts::ReceiptHandle>,
) -> Result<Vec<Outcome>, String> {
    #[allow(clippy::float_cmp)]
    let core = !b.is_empty() && b.top[0] && t.r_center == 0.0;
    add_from(t, b, p, cells, trial, usize::from(core), receipts)
}

/// [`add_predictive_mixing`] at the boundaries from `first` on.
fn add_from(
    t: &mut MixTable,
    b: &ConvBoundaries,
    p: &Predictive,
    cells: &PredictiveCells,
    trial: &mut dyn TrialMix,
    first: usize,
    receipts: Option<&crate::receipts::ReceiptHandle>,
) -> Result<Vec<Outcome>, String> {
    p.check()?;
    let nz = t.nz();
    let mut out = Vec::new();
    let mut mix_mask = vec![false; nz];
    for i in first..b.len() {
        // No predictive mixing at the surface boundary.
        if b.loc[i] == 0 {
            continue;
        }
        for (j, ps) in p.sets.iter().enumerate() {
            let zone_type = match ps.zone_type {
                ZoneType::BurnH => b.burn_h[i],
                ZoneType::BurnHe => b.burn_he[i],
                ZoneType::BurnZ => b.burn_z[i],
                ZoneType::Nonburn => {
                    !(b.burn_h[i] || b.burn_he[i] || b.burn_z[i])
                }
                ZoneType::Any => true,
            };
            let is_core = i == 0 && t.r_center == 0.0 && b.top[i];
            let is_surf = if b.top[i] {
                b.loc[i] == 0
            } else {
                b.loc.get(i + 1) == Some(&0)
            };
            let zone_loc = match ps.zone_loc {
                PredZoneLoc::Core => is_core,
                PredZoneLoc::Shell => !(is_core || is_surf),
                PredZoneLoc::Surf => is_surf,
                PredZoneLoc::Any => true,
            };
            let bdy_loc = match ps.bdy_loc {
                BdyLoc::Bottom => !b.top[i],
                BdyLoc::Top => b.top[i],
                BdyLoc::Any => true,
            };
            if !(zone_type && zone_loc && bdy_loc) {
                continue;
            }
            if b.q[i] < ps.bdy_q_min || b.q[i] > ps.bdy_q_max {
                continue;
            }
            if let Some(o) = do_predictive_mixing(
                t,
                b,
                i,
                j,
                ps,
                cells,
                trial,
                &mut mix_mask,
                receipts,
            )? {
                out.push(o);
            }
            // At most one set per boundary.
            break;
        }
    }
    if let Some(k) = t.d.iter().position(|d| !d.is_finite()) {
        return Err(format!("predictive mixing: non-finite D_mix at face {k}"));
    }
    Ok(out)
}

/// Mass-weighted mean composition of cells `k_top..=k_bot`, without and
/// with one step of burning, each clipped to `[0, 1]` and renormalised
/// (`eval_abundances`, `:633-667`).
fn eval_abundances(
    cells: &PredictiveCells,
    k_bot: usize,
    k_top: usize,
    xa: &mut [f64],
    xa_burn: &mut [f64],
) -> Result<(), String> {
    let sp = cells.species;
    let mc = cells.dm[k_top..=k_bot].iter().fold(0.0, |a, v| a + v);
    cells.dxdt_nuc.read(k_top, k_bot, &mut |dxdt| {
        for l in 0..sp {
            let (mut s_xa, mut s_burn) = (0.0, 0.0);
            for k in k_top..=k_bot {
                let i = k * sp + l;
                s_xa += cells.dm[k] * cells.xa[i];
                s_burn += cells.dm[k] * dxdt[i] * cells.dt;
            }
            let x = s_xa / mc;
            // MESA's `MAX(MIN(x, 1), 0)` (a NaN becomes 1, where `clamp`
            // would keep it).
            #[allow(clippy::manual_clamp)]
            {
                xa[l] = x.min(1.0).max(0.0);
                xa_burn[l] = (x + s_burn / mc).min(1.0).max(0.0);
            }
        }
    })?;
    let s: f64 = xa.iter().sum();
    for v in xa.iter_mut() {
        *v /= s;
    }
    let s: f64 = xa_burn.iter().sum();
    for v in xa_burn.iter_mut() {
        *v /= s;
    }
    Ok(())
}

/// `MINVAL(gradr/grada) - 1` over the faces of the trial other than the
/// growing one (`:413-427`); `+inf` with none.
fn superad_min(f: &TrialFaces, outward: bool, k_a: usize, k_b: usize) -> f64 {
    let (lo, hi) = if outward {
        (k_a + 1, k_b)
    } else {
        (k_a, k_b.saturating_sub(1))
    };
    let mut m = f64::INFINITY;
    if lo <= hi {
        for k in lo..=hi {
            let r = f.gradr[k] / f.grada[k];
            if r < m {
                m = r;
            }
        }
    }
    m - 1.0
}

/// Fortran's `SIGN(1, x)` with IEEE signed zeros (gfortran): `-1` when the
/// sign bit of `x` is set.
fn sign_negative(x: f64) -> bool {
    x.is_sign_negative()
}

/// MESA's `do_predictive_mixing` (`:196-630`) at boundary `i` with set
/// `ps` (index `j`); `None` when the zone does not grow.
// MESA's names: `cz` the convection zone, `ez` its Ledoux extension,
// `mz` the trial mixed zone.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names
)]
fn do_predictive_mixing(
    t: &mut MixTable,
    b: &ConvBoundaries,
    i: usize,
    j: usize,
    ps: &PredictiveSet,
    cells: &PredictiveCells,
    trial: &mut dyn TrialMix,
    mix_mask: &mut [bool],
    receipts: Option<&crate::receipts::ReceiptHandle>,
) -> Result<Option<Outcome>, String> {
    let nz = t.nz();
    let sp = cells.species;
    let superad_thresh = ps.superad_thresh.max(0.0);
    if let Some(rc) = receipts {
        rc.take(
            "predictive_superad_thresh",
            crate::receipts::ReceiptValue::Float(superad_thresh),
            "do_predictive_mixing",
            "crates/spyres-next-star/src/predictive.rs:777",
        );
    }
    // Cells spanning the convection zone, with the cells holding its
    // boundaries (`:283-313`).
    let outward = b.top[i];
    let (k_top_cz, k_bot_cz) = if outward {
        let k_bot = if i == 0 {
            nz - 1
        } else {
            if b.top[i - 1] {
                return Err(format!(
                    "predictive mixing: double top boundary at {i}"
                ));
            }
            b.loc[i - 1] - 1
        };
        (b.loc[i], k_bot)
    } else {
        let k_top = if i + 1 == b.len() {
            0
        } else {
            if !b.top[i + 1] {
                return Err(format!(
                    "predictive mixing: double bottom boundary at {i}"
                ));
            }
            b.loc[i + 1]
        };
        (k_top, b.loc[i] - 1)
    };
    let mut xa_ez = vec![0.0; sp];
    let mut xa_ez_burn = vec![0.0; sp];
    eval_abundances(cells, k_bot_cz, k_top_cz, &mut xa_ez, &mut xa_ez_burn)?;
    let (mut k_top_ez, mut k_bot_ez) = (k_top_cz, k_bot_cz);
    let mut ledoux_extension = cells.ledoux;
    let mut xa_mz = vec![0.0; sp];
    let mut xa_mz_burn = vec![0.0; sp];
    let mut f = TrialFaces::new(nz);
    // Signed cell indices, so that leaving the model mirrors MESA's
    // `k_top_mz < 1` and `k_bot_mz > nz`.
    let (mut top, mut bot) = (k_top_cz.cast_signed(), k_bot_cz.cast_signed());
    let exit = loop {
        if outward {
            top -= 1;
        } else {
            bot += 1;
        }
        if (outward && top < 0) || (!outward && bot >= nz.cast_signed()) {
            break Exit::OutOfBounds;
        }
        #[allow(clippy::cast_sign_loss)]
        let (k_top_mz, k_bot_mz) = (top as usize, bot as usize);
        eval_abundances(
            cells,
            k_bot_mz,
            k_top_mz,
            &mut xa_mz,
            &mut xa_mz_burn,
        )?;
        begin_trial(trial, &mut f, k_top_mz, k_bot_mz, &xa_mz_burn)?;
        let (k_a, k_b) = (k_top_mz + 1, k_bot_mz);
        // The growing face: read by the ingestion limit and the
        // non-convective test below.
        let k_grow = if outward { k_a } else { k_b };
        if ledoux_extension {
            // The Schwarzschild boundary of the unmixed model (`:344-363`).
            if (k_a..=k_b).all(|k| t.gradr[k] > t.grada[k]) {
                k_top_ez = k_top_mz;
                k_bot_ez = k_bot_mz;
                eval_abundances(
                    cells,
                    k_bot_ez,
                    k_top_ez,
                    &mut xa_ez,
                    &mut xa_ez_burn,
                )?;
            } else {
                ledoux_extension = false;
            }
        }
        if !ledoux_extension {
            if let Some(ir) = ps.avoid_reversal {
                if sign_negative(xa_mz_burn[ir] - xa_ez[ir])
                    != sign_negative(xa_ez_burn[ir] - xa_ez[ir])
                {
                    break Exit::Reversal;
                }
            }
            if let Some((ii, factor)) = ps.limit_ingestion {
                let sum = |a: usize, b: usize| {
                    cells.dm[a..=b].iter().fold(0.0, |s, v| s + v)
                };
                let (dm_mz, dm_ez) =
                    (sum(k_top_mz, k_bot_mz), sum(k_top_ez, k_bot_ez));
                let m_ingest = xa_mz[ii] * dm_mz - xa_ez[ii] * dm_ez;
                need_faces(trial, &mut f, k_grow..=k_grow)?;
                if m_ingest > ingest_limit(t, cells, &f, factor, k_grow) {
                    break Exit::Ingestion;
                }
            }
        }
        need_faces(trial, &mut f, k_grow..=k_grow)?;
        if f.gradr[k_grow] < f.grada[k_grow] {
            break Exit::NonConvective;
        }
        // `superad_min` reads every face of the trial but the growing one.
        need_faces(trial, &mut f, k_a..=k_b)?;
        if superad_min(&f, outward, k_a, k_b) <= superad_thresh {
            break Exit::Split;
        }
    };
    // Back off by one cell (`:497-503`).
    if outward {
        top += 1;
    } else {
        bot -= 1;
    }
    #[allow(clippy::cast_sign_loss)]
    let (k_top_mz, k_bot_mz) = (top as usize, bot as usize);
    // MESA checks the mask and then clears it rather than setting it
    // (`:507-514`), so the check never fires after the first boundary.
    if mix_mask[k_top_mz..=k_bot_mz].iter().any(|v| *v) {
        return Err("predictive mixing: double predictive".into());
    }
    mix_mask[k_top_mz..=k_bot_mz].fill(false);
    if (outward && k_top_mz == k_top_cz) || (!outward && k_bot_mz == k_bot_cz) {
        return Ok(Some(Outcome {
            boundary: i,
            set: j,
            exit,
            zone: (k_top_mz, k_bot_mz),
            faces: 0,
        }));
    }
    // The coefficients of the backed-off zone (`:530-545`).
    eval_abundances(cells, k_bot_mz, k_top_mz, &mut xa_mz, &mut xa_mz_burn)?;
    begin_trial(trial, &mut f, k_top_mz, k_bot_mz, &xa_mz_burn)?;
    let (k_a_eval, k_b_eval) = (k_top_mz + 1, k_bot_mz);
    // The faces written below (`D`, velocity) and the face `k_b` that
    // places the new boundary (`grad_ad`, `grad_rad`), found from the
    // classes alone, as the loops below find them.
    let (w_lo, w_hi) = if outward {
        let mut k = k_top_cz;
        let mut lo = k_a_eval;
        loop {
            if t.class[k] == MixClass::Convective {
                lo = k + 1;
                break;
            }
            if k <= k_a_eval {
                break;
            }
            k -= 1;
        }
        (lo, k_top_cz.max(lo))
    } else {
        let hi = ((k_bot_cz + 1)..=k_b_eval)
            .find(|&k| t.class[k] == MixClass::Convective)
            .map_or(k_b_eval, |k| k - 1);
        ((k_bot_cz + 1).min(hi), hi)
    };
    // Only faces of this trial are formed. The one face read below that
    // can lie outside it is `k_b = k_bot_cz` of an inward search from a
    // one-cell zone (face `k_top_cz`), which no trial of the search
    // covers, so it holds the zero of `TrialFaces::new` as before lazy
    // trials (`#2225`).
    let (n_lo, n_hi) = (w_lo.max(k_a_eval), w_hi.min(k_b_eval));
    if n_lo <= n_hi {
        need_faces(trial, &mut f, n_lo..=n_hi)?;
    }
    // Write them, stopping at an adjacent convection zone (`:550-583`).
    let mut faces = 0;
    let mut k_b = if outward { k_a_eval } else { k_b_eval };
    if outward {
        let mut k = k_top_cz;
        loop {
            if t.class[k] == MixClass::Convective {
                k_b = k + 1;
                break;
            }
            apply_face(t, k, f.d[k], f.vc[k]);
            faces += 1;
            if k <= k_a_eval {
                break;
            }
            k -= 1;
        }
    } else {
        for k in (k_bot_cz + 1)..=k_b_eval {
            if t.class[k] == MixClass::Convective {
                k_b = k - 1;
                break;
            }
            apply_face(t, k, f.d[k], f.vc[k]);
            faces += 1;
        }
    }
    // The new boundary's place inside its cell (`:589-621`).
    if outward {
        t.cz_bdy_dq[k_top_cz] = 0.0;
        if k_b > 0 {
            let dg0 = t.grada[k_b - 1] - t.gradr[k_b - 1];
            let dg1 = f.grada[k_b] - f.gradr[k_b];
            if dg0 * dg1 < 0.0 {
                set_bdy_dq(t, k_top_mz, dg0, dg1)?;
            }
        }
    } else {
        t.cz_bdy_dq[k_bot_cz] = 0.0;
        if k_b + 1 < nz {
            let dg0 = f.grada[k_b] - f.gradr[k_b];
            let dg1 = t.grada[k_b + 1] - t.gradr[k_b + 1];
            if dg0 * dg1 < 0.0 {
                set_bdy_dq(t, k_bot_mz, dg0, dg1)?;
            }
        }
    }
    Ok(Some(Outcome {
        boundary: i,
        set: j,
        exit,
        zone: (k_top_mz, k_bot_mz),
        faces,
    }))
}

fn set_bdy_dq(
    t: &mut MixTable,
    k: usize,
    dg0: f64,
    dg1: f64,
) -> Result<(), String> {
    let x0 = find0(0.0, dg0, t.dq[k], dg1);
    if x0 < 0.0 || x0 > t.dq[k] {
        return Err(format!(
            "predictive mixing: bad cz_bdy_dq {x0} at cell {k} (dq {})",
            t.dq[k]
        ));
    }
    t.cz_bdy_dq[k] = x0;
    Ok(())
}

/// Writes a predicted face (`:566-581`): `cdc` with MESA's face density
/// `(dq_{k-1} rho_k + dq_k rho_{k-1}) / (dq_{k-1} + dq_k)`.
fn apply_face(t: &mut MixTable, k: usize, d: f64, vc: f64) {
    let rho = if k > 0 {
        (t.dq[k - 1] * t.rho[k] + t.dq[k] * t.rho[k - 1])
            / (t.dq[k - 1] + t.dq[k])
    } else {
        t.rho[k]
    };
    let s = crate::consts::FOUR_PI * t.r[k] * t.r[k] * rho;
    t.cdc[k] = s * s * d;
    t.d[k] = d;
    t.conv_vel[k] = vc;
    t.class[k] = MixClass::Convective;
}

/// The ingestion limit at face `k` (`eval_ingest_limit`, `:930-963`,
/// which cites Spruit 2015; the control's documentation cites eq. 2 of
/// Constantino, Campbell & Lattanzio 2017).
fn ingest_limit(
    t: &MixTable,
    cells: &PredictiveCells,
    f: &TrialFaces,
    factor: f64,
    k: usize,
) -> f64 {
    let t_face = if k == 0 {
        cells.t[0]
    } else {
        let alfa = t.dq[k - 1] / (t.dq[k - 1] + t.dq[k]);
        let beta = 1.0 - alfa;
        alfa * cells.t[k] + beta * cells.t[k - 1]
    };
    factor
        * (crate::consts::AMU * cells.lum[k] / (crate::consts::BOLTZM * t_face))
        * (1.0 - f.grada[k] / f.gradr[k])
        * cells.dt
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::receipts::{Claim, Expectation, ReceiptHandle, ReceiptValue};

    struct StubTrial {
        gradr: f64,
        grada: f64,
    }

    impl TrialMix for StubTrial {
        fn begin(
            &mut self,
            _k_top: usize,
            _k_bot: usize,
            _xa: &[f64],
        ) -> Result<(), String> {
            Ok(())
        }

        fn need(
            &mut self,
            faces: std::ops::RangeInclusive<usize>,
            out: &mut TrialFaces,
        ) -> Result<(), String> {
            for k in faces {
                out.gradr[k] = self.gradr;
                out.grada[k] = self.grada;
                out.d[k] = 1.0e10;
                out.vc[k] = 1.0e4;
            }
            Ok(())
        }
    }

    fn make_table(nz: usize) -> MixTable {
        MixTable {
            r_center: 0.0,
            dq: vec![1.0 / nz as f64; nz],
            r: (0..nz).map(|k| (nz - k) as f64 * 1.0e9).collect(),
            rho: vec![1.0; nz],
            cdc: vec![0.0; nz],
            d: vec![0.0; nz],
            conv_vel: vec![0.0; nz],
            gradr: vec![0.3; nz],
            grada: vec![0.4; nz],
            class: vec![MixClass::None; nz],
            cz_bdy_dq: vec![0.0; nz],
            ..MixTable::default()
        }
    }

    #[test]
    fn second_non_replaced_set_records_superad_thresh_receipt() {
        let nz = 10;
        let mut t = make_table(nz);
        t.class[4..=6].fill(MixClass::Convective);
        t.class[8..=9].fill(MixClass::Convective);
        let b = ConvBoundaries {
            loc: vec![8, 7, 4],
            top: vec![true, false, true],
            q: vec![0.2, 0.3, 0.6],
            burn_h: vec![true, false, false],
            burn_he: vec![false, true, true],
            burn_z: vec![false, false, false],
        };
        let mut core_set =
            PredictiveSet::new(ZoneType::Any, PredZoneLoc::Core, BdyLoc::Top);
        core_set.superad_thresh = 0.005;
        let mut shell_set = PredictiveSet::new(
            ZoneType::BurnHe,
            PredZoneLoc::Shell,
            BdyLoc::Top,
        );
        shell_set.superad_thresh = 0.025;
        let p = Predictive {
            sets: vec![core_set, shell_set],
            by_name: Vec::new(),
        };
        let dm = vec![1.0; nz];
        let xa = vec![0.5; nz];
        let dxdt = vec![0.0; nz];
        let temp = vec![1.0e7; nz];
        let lum = vec![1.0e34; nz];
        let cells = PredictiveCells {
            dm: &dm,
            xa: &xa,
            dxdt_nuc: Rates::Given(&dxdt),
            species: 1,
            dt: 1.0,
            t: &temp,
            lum: &lum,
            ledoux: false,
        };
        let rc = ReceiptHandle::new(vec![Expectation {
            group: "controls",
            name: "predictive_superad_thresh".to_owned(),
            value: ReceiptValue::Present,
            source: "test:1".to_owned(),
            waiting_on: None,
        }]);
        let mut trial = StubTrial {
            gradr: 0.3,
            grada: 0.4,
        };
        add_predictive_mixing_outside_core_with_receipts(
            &mut t,
            &b,
            &p,
            &cells,
            &mut trial,
            Some(&rc),
        )
        .expect("predictive search");
        assert!(matches!(
            rc.claim("predictive_superad_thresh"),
            Some(Claim::Taken {
                routine: "do_predictive_mixing",
                value: ReceiptValue::Float(v),
                ..
            }) if (v - 0.025).abs() <= 1e-15
        ));
        assert!(rc.verify_after_step1().expect("verified").is_some());

        // No matching non-core boundary: no fake Taken claim is recorded.
        let rc_none = ReceiptHandle::new(Vec::new());
        let b_core_only = ConvBoundaries {
            loc: vec![8],
            top: vec![true],
            q: vec![0.2],
            burn_h: vec![true],
            burn_he: vec![false],
            burn_z: vec![false],
        };
        add_predictive_mixing_outside_core_with_receipts(
            &mut t,
            &b_core_only,
            &p,
            &cells,
            &mut trial,
            Some(&rc_none),
        )
        .expect("core-only skipped");
        assert!(rc_none.claim("predictive_superad_thresh").is_none());
    }
}
