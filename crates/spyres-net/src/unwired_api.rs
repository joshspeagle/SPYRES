// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired M9 compatibility layer and auxiliary routines for `spyres-net`:
//! - Burner callback traits and forwarding helpers
//!   (`net/private/burner_derivs.inc`, `net/private/burner_jakob.inc`,
//!   `net/public/burner_const_density_get_eos_info.inc`,
//!   `net/public/burner_finish_substep.inc`).
//! - Handle-based network builder, parameter setters, and index table
//!   queries (`net/private/net_initialize.f90`, `net/public/net_def.f90`,
//!   `net/public/net_lib.f90`).
//! - `approx21` size queries (`net/private/net_approx21.f90`), nucleon balance
//!   check (`net/private/net_derivs_support.f90`), and nuclear Q/binding
//!   helpers (`neutrino_Q`, `eval_neutrino_Q`, `isoB`).

use spyres_chem::{NuclideCatalog, DEL_MN, DEL_MP};
use spyres_rates::{RatesCatalog, NUM_BUNDLED_REACTIONS};

use crate::derivs_support::{do_clean1, do_clean_up_fractions};
use crate::net_bundle::SPECIAL_CASE_REACTIONS;
use crate::parser::{builtin_net_files, ParsedNetDef};
use crate::types::{
    NetError, NetGeneralInfo, APPROX21_CO56_NUM_MESA_REACTIONS,
    APPROX21_CO56_NUM_REACTIONS, APPROX21_NUM_MESA_REACTIONS,
    APPROX21_NUM_REACTIONS, RATTAB_TLO,
};

/// Species count in standard 21-isotope `approx21`
/// (`species_21 = 21`, `net/private/net_approx21.f90:35`).
pub const APPROX21_SPECIES: usize = 21;

/// Species count in `approx21_plus_co56`
/// (`species_co56 = 22`, `net/private/net_approx21.f90:35`).
pub const APPROX21_CO56_SPECIES: usize = 22;

/// EOS outputs required by a constant-density nuclear burner
/// (`net/public/burner_const_density_get_eos_info.inc:1-15`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ConstDensityEosInfo {
    /// Specific heat capacity at constant volume $c_v$.
    pub cv: f64,
    /// Logarithmic temperature derivative $\partial c_v / \partial \ln T$.
    pub d_cv_dlnt: f64,
    /// Electron degeneracy parameter $\eta$.
    pub eta: f64,
    /// Logarithmic temperature derivative $\partial \eta / \partial \ln T$.
    pub d_eta_dlnt: f64,
}

/// Callback signature matching the `derivs` burner interface
/// (`net/private/burner_derivs.inc:1-7`).
pub trait BurnerDerivs {
    /// Evaluates ODE right-hand side `dydt` at coordinate `x` and state `y`.
    fn eval_derivs(
        &mut self,
        x: f64,
        y: &[f64],
        dydt: &mut [f64],
        nvar: usize,
    ) -> Result<(), NetError>;
}

impl<F> BurnerDerivs for F
where
    F: FnMut(f64, &[f64], &mut [f64], usize) -> Result<(), NetError>,
{
    fn eval_derivs(
        &mut self,
        x: f64,
        y: &[f64],
        dydt: &mut [f64],
        nvar: usize,
    ) -> Result<(), NetError> {
        self(x, y, dydt, nvar)
    }
}

/// Invokes a [`BurnerDerivs`] callback implementation
/// (`derivs`, `net/private/burner_derivs.inc:1-7`).
pub fn burner_derivs_interface<D: BurnerDerivs + ?Sized>(
    cb: &mut D,
    x: f64,
    y: &[f64],
    dydt: &mut [f64],
    nvar: usize,
) -> Result<(), NetError> {
    cb.eval_derivs(x, y, dydt, nvar)
}

/// Callback signature matching the `jakob` burner interface
/// (`net/private/burner_jakob.inc:1-8`).
pub trait BurnerJakob {
    /// Evaluates Jacobian `dfdy` (`[nvar, nvar]`) at coordinate `x` and state `y`.
    fn eval_jakob(
        &mut self,
        x: f64,
        y: &[f64],
        dfdy: &mut [f64],
        nvar: usize,
    ) -> Result<(), NetError>;
}

impl<F> BurnerJakob for F
where
    F: FnMut(f64, &[f64], &mut [f64], usize) -> Result<(), NetError>,
{
    fn eval_jakob(
        &mut self,
        x: f64,
        y: &[f64],
        dfdy: &mut [f64],
        nvar: usize,
    ) -> Result<(), NetError> {
        self(x, y, dfdy, nvar)
    }
}

/// Invokes a [`BurnerJakob`] callback implementation
/// (`jakob`, `net/private/burner_jakob.inc:1-8`).
pub fn burner_jakob_interface<J: BurnerJakob + ?Sized>(
    cb: &mut J,
    x: f64,
    y: &[f64],
    dfdy: &mut [f64],
    nvar: usize,
) -> Result<(), NetError> {
    cb.eval_jakob(x, y, dfdy, nvar)
}

/// Callback signature for constant-density burner EOS evaluations
/// (`net/public/burner_const_density_get_eos_info.inc:1-15`).
pub trait ConstDensityEosCallback {
    /// Evaluates constant-density EOS quantities (`Cv`, `dCv/dlnT`, `eta`,
    /// `d_eta/dlnT`) for mass fractions `xa` at `(rho, T)`.
    fn eval_eos_info(
        &mut self,
        eos_handle: i32,
        species: usize,
        chem_id: &[usize],
        net_iso: &[usize],
        xa: &[f64],
        rho: f64,
        log_rho: f64,
        temp: f64,
        log_temp: f64,
    ) -> Result<ConstDensityEosInfo, NetError>;
}

impl<F> ConstDensityEosCallback for F
where
    F: FnMut(
        i32,
        usize,
        &[usize],
        &[usize],
        &[f64],
        f64,
        f64,
        f64,
        f64,
    ) -> Result<ConstDensityEosInfo, NetError>,
{
    fn eval_eos_info(
        &mut self,
        eos_handle: i32,
        species: usize,
        chem_id: &[usize],
        net_iso: &[usize],
        xa: &[f64],
        rho: f64,
        log_rho: f64,
        temp: f64,
        log_temp: f64,
    ) -> Result<ConstDensityEosInfo, NetError> {
        self(
            eos_handle, species, chem_id, net_iso, xa, rho, log_rho, temp,
            log_temp,
        )
    }
}

/// Forwards a constant-density EOS evaluation to a caller-supplied
/// [`ConstDensityEosCallback`]
/// (`net/public/burner_const_density_get_eos_info.inc:1-15`).
pub fn get_eos_info_for_burn_at_const_density<
    C: ConstDensityEosCallback + ?Sized,
>(
    cb: &mut C,
    eos_handle: i32,
    species: usize,
    chem_id: &[usize],
    net_iso: &[usize],
    xa: &[f64],
    rho: f64,
    log_rho: f64,
    temp: f64,
    log_temp: f64,
) -> Result<ConstDensityEosInfo, NetError> {
    cb.eval_eos_info(
        eos_handle, species, chem_id, net_iso, xa, rho, log_rho, temp, log_temp,
    )
}

/// Callback signature invoked at the completion of each burner substep
/// (`net/public/burner_finish_substep.inc:1-7`).
pub trait BurnerFinishSubstep {
    /// Receives substep index `nstp`, integration time `time`, and state `y`.
    fn finish_substep(
        &mut self,
        nstp: usize,
        time: f64,
        y: &[f64],
    ) -> Result<(), NetError>;
}

impl<F> BurnerFinishSubstep for F
where
    F: FnMut(usize, f64, &[f64]) -> Result<(), NetError>,
{
    fn finish_substep(
        &mut self,
        nstp: usize,
        time: f64,
        y: &[f64],
    ) -> Result<(), NetError> {
        self(nstp, time, y)
    }
}

/// Forwards substep completion notification to a caller-supplied
/// [`BurnerFinishSubstep`] callback
/// (`net/public/burner_finish_substep.inc:1-7`).
pub fn burner_finish_substep<F: BurnerFinishSubstep + ?Sized>(
    cb: &mut F,
    nstp: usize,
    time: f64,
    y: &[f64],
) -> Result<(), NetError> {
    cb.finish_substep(nstp, time, y)
}

/// Returns total number of reactions in `approx21` or `approx21_plus_co56`
/// (`num_reactions`, `net/private/net_approx21.f90:3339-3348`).
#[must_use]
pub const fn approx21_num_reactions(plus_co56: bool) -> usize {
    if plus_co56 {
        APPROX21_CO56_NUM_REACTIONS
    } else {
        APPROX21_NUM_REACTIONS
    }
}

/// Returns number of MESA rate-table reactions in `approx21` or
/// `approx21_plus_co56`
/// (`num_mesa_reactions`, `net/private/net_approx21.f90:3351-3360`).
#[must_use]
pub const fn approx21_num_mesa_reactions(plus_co56: bool) -> usize {
    if plus_co56 {
        APPROX21_CO56_NUM_MESA_REACTIONS
    } else {
        APPROX21_NUM_MESA_REACTIONS
    }
}

/// Returns active species count in `approx21` (`21`) or `approx21_plus_co56`
/// (`22`) (`species`, `net/private/net_approx21.f90:3362-3371`).
#[must_use]
pub const fn approx21_species(plus_co56: bool) -> usize {
    if plus_co56 {
        APPROX21_CO56_SPECIES
    } else {
        APPROX21_SPECIES
    }
}

/// Checks nucleon number conservation `|lhs - rhs| < 1e-6` for the 1-based
/// network reaction `reaction_idx`
/// (`check_balance`, `net/private/net_derivs_support.f90:439-450`).
pub fn check_balance(
    g: &NetGeneralInfo,
    reaction_idx: usize,
    lhs: f64,
    rhs: f64,
) -> Result<(), NetError> {
    if lhs == rhs {
        return Ok(());
    }
    if (lhs - rhs).abs() < 1.0e-6 {
        return Ok(());
    }
    let rxn_name = reaction_idx
        .checked_sub(1)
        .and_then(|idx| g.reactions.get(idx))
        .map_or("unknown", |r| r.name.as_str());
    Err(NetError::InvalidReactionOrIso(format!(
        "non-conservation of nucleons in reaction {rxn_name}: \
         lhs={lhs}, rhs={rhs}"
    )))
}

/// Initializes immutable `net` reference catalogs matching
/// `net_init` (`net/public/net_lib.f90:36-44`), `do_net_def_init`
/// (`net/public/net_def.f90:332-362`), and `init_special_case_reaction_info`
/// (`net/private/net_initialize.f90:2155-2295`).
pub fn net_init() -> Result<(), NetError> {
    let nuclides = NuclideCatalog::builtin_ref();
    let rates = RatesCatalog::builtin();
    let nets = builtin_net_files();
    if nuclides.is_empty()
        || rates.reactions.is_empty()
        || nets.is_empty()
        || SPECIAL_CASE_REACTIONS.is_empty()
    {
        return Err(NetError::ParseError(
            "failed to initialize built-in net catalogs".to_string(),
        ));
    }
    Ok(())
}

/// Mutable handle state mirroring MESA `Net_General_Info` during sequential
/// isotope/reaction definition and parameter configuration
/// (`net/public/net_def.f90:70-166,391-409,577-623`).
#[derive(Debug, Clone)]
pub struct NetHandle {
    /// Whether this handle slot is active (`in_use` in `net_def.f90:159`).
    pub in_use: bool,
    /// Whether `start_net_def` has initialized `net_iso` and `net_reaction`.
    pub def_started: bool,
    /// Whether definition has completed (`net_has_been_defined`).
    pub net_has_been_defined: bool,
    /// Source `.net` filename (cleared to `""` by `start_net_def`).
    pub net_filename: String,
    /// 1-based lookup `net_iso[chem_id]` (`0` = absent, `1` = added during def,
    /// `1..=num_isos` after finish; index `0` unused).
    pub net_iso: Vec<usize>,
    /// 1-based lookup `net_reaction[reaction_id]` (`0` = absent, `1` = added,
    /// `1..=num_reactions` after finish; index `0` unused).
    pub net_reaction: Vec<usize>,
    /// Ordered 1-based `chem_id` table (`len = num_isos`).
    pub chem_id: Vec<usize>,
    /// Ordered 1-based `reaction_id` table (`len = num_reactions`).
    pub reaction_id: Vec<usize>,
    /// Fake $T_9$ factor for `fe56ec` in `approx21` (`1e-4` default).
    pub fe56ec_fake_factor: f64,
    /// Minimum $T$ for `fe56ec_fake_factor` (`3e9` default).
    pub min_t_for_fe56ec_fake_factor: f64,
    /// Lower $\log_{10} T$ rate cutoff (`rattab_tlo` default).
    pub log_tcut_lo: f64,
    /// Blending $\log_{10} T$ rate cutoff (`rattab_tlo + 0.1` default).
    pub log_tcut_lim: f64,
    /// Lower $\log_{10} T$ threshold for `eps_nuc` cancellation (`9.4` default).
    pub log_t_lo_eps_nuc_cancel: f64,
    /// Upper $\log_{10} T$ threshold for full `eps_nuc` cancellation (`9.5` default).
    pub log_t_hi_eps_nuc_cancel: f64,
    /// Optional compiled [`NetGeneralInfo`] synced with parameter updates.
    pub info: Option<NetGeneralInfo>,
}

impl Default for NetHandle {
    fn default() -> Self {
        Self::new()
    }
}

impl NetHandle {
    /// Allocates and initializes a handle with upstream MESA defaults
    /// (`init_net_handle_data`, `net/public/net_def.f90:391-409`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            in_use: true,
            def_started: false,
            net_has_been_defined: false,
            net_filename: String::new(),
            net_iso: Vec::new(),
            net_reaction: Vec::new(),
            chem_id: Vec::new(),
            reaction_id: Vec::new(),
            fe56ec_fake_factor: 1.0e-4,
            min_t_for_fe56ec_fake_factor: 3.0e9,
            log_tcut_lo: RATTAB_TLO,
            log_tcut_lim: RATTAB_TLO + 0.1,
            log_t_lo_eps_nuc_cancel: 9.4,
            log_t_hi_eps_nuc_cancel: 9.5,
            info: None,
        }
    }

    /// Wraps an existing compiled [`NetGeneralInfo`] in a [`NetHandle`].
    #[must_use]
    pub fn from_general_info(g: NetGeneralInfo) -> Self {
        let rates_max = RatesCatalog::builtin().reactions.len();
        let max_rxn_id = g
            .reactions
            .iter()
            .map(|r| r.id)
            .max()
            .unwrap_or(0)
            .max(rates_max);
        let mut net_reaction = vec![0_usize; max_rxn_id + 1];
        let mut reaction_id = Vec::with_capacity(g.reactions.len());
        for (idx, rxn) in g.reactions.iter().enumerate() {
            reaction_id.push(rxn.id);
            if rxn.id > 0 && rxn.id < net_reaction.len() {
                net_reaction[rxn.id] = idx + 1;
            }
        }
        Self {
            in_use: true,
            def_started: true,
            net_has_been_defined: true,
            net_filename: g.net_filename.clone(),
            net_iso: g.net_iso.clone(),
            net_reaction,
            chem_id: g.chem_id.clone(),
            reaction_id,
            fe56ec_fake_factor: g.fe56ec_fake_factor,
            min_t_for_fe56ec_fake_factor: g.min_t_for_fe56ec_fake_factor,
            log_tcut_lo: g.log_tcut_lo,
            log_tcut_lim: g.log_tcut_lim,
            log_t_lo_eps_nuc_cancel: 9.4,
            log_t_hi_eps_nuc_cancel: 9.5,
            info: Some(g),
        }
    }

    /// Finalizes `chem_id`, `reaction_id`, and 1-based lookup indices on the
    /// handle (`setup_iso_info` / `setup_reaction_info`,
    /// `net/private/net_initialize.f90:1845-1874`).
    pub fn finish_def(&mut self) -> Result<(), NetError> {
        if !self.in_use || !self.def_started {
            return Err(NetError::ParseError(
                "must call start_net_def before finish_def".to_string(),
            ));
        }
        let mut chem_id = Vec::new();
        let mut iso_num = 0_usize;
        for cid in 1..self.net_iso.len() {
            if self.net_iso[cid] != 0 {
                iso_num += 1;
                self.net_iso[cid] = iso_num;
                chem_id.push(cid);
            }
        }
        if chem_id.is_empty() {
            return Err(NetError::ParseError(
                "cannot finish net_def with 0 isotopes".to_string(),
            ));
        }
        let mut reaction_id = Vec::new();
        let mut rxn_num = 0_usize;
        for ir in 1..self.net_reaction.len() {
            if self.net_reaction[ir] != 0 {
                rxn_num += 1;
                self.net_reaction[ir] = rxn_num;
                reaction_id.push(ir);
            }
        }
        self.chem_id = chem_id;
        self.reaction_id = reaction_id;
        self.net_has_been_defined = true;
        Ok(())
    }

    /// Allocates and compiles the full [`NetGeneralInfo`] tables from the
    /// handle's finalized isotope and reaction sets (`net_setup_tables`,
    /// `net/public/net_lib.f90:329-355`).
    pub fn setup_tables(&mut self) -> Result<(), NetError> {
        if !self.in_use || !self.net_has_been_defined {
            return Err(NetError::ParseError(
                "must call finish_def before setup_tables".to_string(),
            ));
        }
        let parsed = ParsedNetDef::from_ids(&self.chem_id, &self.reaction_id)?;
        let mut g = NetGeneralInfo::from_parsed(parsed)?;
        g.fe56ec_fake_factor = self.fe56ec_fake_factor;
        g.min_t_for_fe56ec_fake_factor = self.min_t_for_fe56ec_fake_factor;
        g.log_tcut_lo = self.log_tcut_lo;
        g.log_tcut_lim = self.log_tcut_lim;
        self.info = Some(g);
        Ok(())
    }

    fn require_active(&self, ctx: &str) -> Result<(), NetError> {
        if !self.in_use {
            return Err(NetError::InvalidReactionOrIso(format!(
                "invalid net handle for {ctx}"
            )));
        }
        Ok(())
    }
}

/// Initializes a [`NetHandle`] for defining isotopes and reactions
/// (`start_net_def`, `net/private/net_initialize.f90:1189-1218`).
pub fn start_net_def(handle: &mut NetHandle) -> Result<(), NetError> {
    handle.require_active("start_net_def")?;
    let num_chem_isos = NuclideCatalog::builtin_ref().len();
    let rates_max = RatesCatalog::builtin()
        .reactions
        .len()
        .max(NUM_BUNDLED_REACTIONS);
    handle.net_iso.clear();
    handle.net_iso.resize(num_chem_isos + 1, 0);
    handle.net_reaction.clear();
    handle.net_reaction.resize(rates_max + 1, 0);
    handle.chem_id.clear();
    handle.reaction_id.clear();
    handle.def_started = true;
    handle.net_has_been_defined = false;
    handle.net_filename.clear();
    handle.info = None;
    Ok(())
}

fn add_net_iso_inner(
    handle: &mut NetHandle,
    iso_id: usize,
) -> Result<(), NetError> {
    handle.require_active("add_net_iso")?;
    if !handle.def_started || handle.net_has_been_defined {
        return Err(NetError::ParseError(
            "must call net_start_def before calling net_add_iso".to_string(),
        ));
    }
    // Upstream `net/private/net_initialize.f90:1672` checks `iso_id < 0`
    // rather than `<= 0`; reject `0` safely to avoid 0-index OOB (#169, #1322).
    if NuclideCatalog::builtin_ref().get_by_id(iso_id).is_none()
        || iso_id >= handle.net_iso.len()
    {
        return Err(NetError::InvalidReactionOrIso(format!(
            "invalid iso_id {iso_id} (#169, #1322)"
        )));
    }
    handle.net_iso[iso_id] = 1;
    Ok(())
}

/// Marks multiple isotopes as active in `handle`
/// (`add_net_isos`, `net/private/net_initialize.f90:1682-1692`).
pub fn add_net_isos(
    handle: &mut NetHandle,
    iso_ids: &[usize],
) -> Result<(), NetError> {
    for &iso_id in iso_ids {
        add_net_iso_inner(handle, iso_id)?;
    }
    Ok(())
}

fn remove_reactions_for_iso(handle: &mut NetHandle, target_iso: usize) {
    let rates = RatesCatalog::builtin();
    let Ok(target_u16) = u16::try_from(target_iso) else {
        return;
    };
    for ir in 1..handle.net_reaction.len() {
        if handle.net_reaction[ir] == 0 {
            continue;
        }
        let Ok(rxn) = rates.reaction_by_id(ir) else {
            continue;
        };
        let in_match = rxn.in_iso[..rxn.num_in].contains(&target_u16);
        let out_match = rxn.out_iso[..rxn.num_out].contains(&target_u16);
        if in_match || out_match {
            handle.net_reaction[ir] = 0;
        }
    }
}

fn remove_net_iso_inner(
    handle: &mut NetHandle,
    iso_id: usize,
) -> Result<(), NetError> {
    handle.require_active("remove_net_iso")?;
    if !handle.def_started || handle.net_has_been_defined {
        return Err(NetError::ParseError(
            "must call net_start_def before calling net_remove_iso".to_string(),
        ));
    }
    // Upstream `net/private/net_initialize.f90:1716` checks `iso_id < 0`
    // rather than `<= 0`; reject `0` safely (#169, #1322).
    if NuclideCatalog::builtin_ref().get_by_id(iso_id).is_none()
        || iso_id >= handle.net_iso.len()
    {
        return Err(NetError::InvalidReactionOrIso(format!(
            "invalid iso_id {iso_id} (#169, #1322)"
        )));
    }
    handle.net_iso[iso_id] = 0;
    remove_reactions_for_iso(handle, iso_id);
    Ok(())
}

/// Removes multiple isotopes (and dependent reactions) from `handle`
/// (`remove_net_isos`, `net/private/net_initialize.f90:1728-1738`).
pub fn remove_net_isos(
    handle: &mut NetHandle,
    iso_ids: &[usize],
) -> Result<(), NetError> {
    for &iso_id in iso_ids {
        remove_net_iso_inner(handle, iso_id)?;
    }
    Ok(())
}

fn add_net_reaction_inner(
    handle: &mut NetHandle,
    reaction_id: usize,
) -> Result<(), NetError> {
    handle.require_active("add_net_reaction")?;
    if !handle.def_started || handle.net_has_been_defined {
        return Err(NetError::ParseError(
            "must call net_start_def before calling net_add_reaction"
                .to_string(),
        ));
    }
    // Upstream `net/private/net_initialize.f90:1766` checks `reaction_id < 0`
    // rather than `<= 0`; `RatesCatalog::reaction_by_id` rejects `0` and
    // out-of-range IDs safely (#169, #1322).
    RatesCatalog::builtin()
        .reaction_by_id(reaction_id)
        .map_err(|_| {
            NetError::InvalidReactionOrIso(format!(
                "invalid reaction_id for net_add_reaction: {reaction_id} \
                 (#169, #1322)"
            ))
        })?;
    if reaction_id >= handle.net_reaction.len() {
        let new_sz = (reaction_id * 11) / 10 + 100;
        handle.net_reaction.resize(new_sz + 1, 0);
    }
    handle.net_reaction[reaction_id] = 1;
    Ok(())
}

/// Marks multiple predefined reactions as active in `handle`
/// (`add_net_reactions`, `net/private/net_initialize.f90:1788-1798`).
pub fn add_net_reactions(
    handle: &mut NetHandle,
    reaction_ids: &[usize],
) -> Result<(), NetError> {
    for &reaction_id in reaction_ids {
        add_net_reaction_inner(handle, reaction_id)?;
    }
    Ok(())
}

fn remove_net_reaction_inner(
    handle: &mut NetHandle,
    reaction_id: usize,
) -> Result<(), NetError> {
    handle.require_active("remove_net_reaction")?;
    if !handle.def_started || handle.net_has_been_defined {
        return Err(NetError::ParseError(
            "must call net_start_def before calling net_remove_reaction"
                .to_string(),
        ));
    }
    if reaction_id == 0 || reaction_id >= handle.net_reaction.len() {
        return Err(NetError::InvalidReactionOrIso(format!(
            "invalid reaction_id for net_remove_reaction: {reaction_id}"
        )));
    }
    handle.net_reaction[reaction_id] = 0;
    Ok(())
}

/// Removes multiple reactions from `handle`
/// (`remove_net_reactions`, `net/private/net_initialize.f90:1832-1842`).
pub fn remove_net_reactions(
    handle: &mut NetHandle,
    reaction_ids: &[usize],
) -> Result<(), NetError> {
    for &reaction_id in reaction_ids {
        remove_net_reaction_inner(handle, reaction_id)?;
    }
    Ok(())
}

/// Computes approximate beta-decay average neutrino energy in MeV
/// (`neutrino_Q`, `net/private/net_initialize.f90:2144-2152`; Fowler,
/// Caughlan, & Zimmerman 1975, ARAA 12:69, Eq. 1).
///
/// Preserves upstream omission of `abs(...)` relative to `reaclib_input.f90`
/// (`#1229`) and guards catalog bounds against 0/out-of-range IDs (`#169`,
/// `#1322`).
pub fn neutrino_q(i1: usize, i2: usize) -> Result<f64, NetError> {
    let nuclides = NuclideCatalog::builtin_ref();
    let b1 = nuclides
        .get_by_id(i1)
        .ok_or_else(|| {
            NetError::InvalidReactionOrIso(format!(
                "invalid chem_id {i1} in neutrino_Q (#169, #1322)"
            ))
        })?
        .binding_energy;
    let b2 = nuclides
        .get_by_id(i2)
        .ok_or_else(|| {
            NetError::InvalidReactionOrIso(format!(
                "invalid chem_id {i2} in neutrino_Q (#169, #1322)"
            ))
        })?
        .binding_energy;
    let mut sum = b2 - b1 - 0.782_f64 - 1.022_f64;
    sum = 1.0_f64 + sum / 0.511_f64;
    let sum2 = sum * sum;
    Ok(0.5_f64
        * sum
        * 0.511_f64
        * (1.0_f64 - 1.0_f64 / sum2)
        * (1.0_f64 - 1.0_f64 / (4.0_f64 * sum) - 1.0_f64 / (9.0_f64 * sum2)))
}

/// Sets `fe56ec_fake_factor` and `min_t_for_fe56ec_fake_factor` on `handle`
/// (`do_net_set_fe56ec_fake_factor`, `net/public/net_def.f90:577-590`).
pub fn do_net_set_fe56ec_fake_factor(
    handle: &mut NetHandle,
    fe56ec_fake_factor: f64,
    min_t_for_fe56ec_fake_factor: f64,
) -> Result<(), NetError> {
    handle.require_active("do_net_set_fe56ec_fake_factor")?;
    handle.fe56ec_fake_factor = fe56ec_fake_factor;
    handle.min_t_for_fe56ec_fake_factor = min_t_for_fe56ec_fake_factor;
    if let Some(ref mut g) = handle.info {
        g.fe56ec_fake_factor = fe56ec_fake_factor;
        g.min_t_for_fe56ec_fake_factor = min_t_for_fe56ec_fake_factor;
    }
    Ok(())
}

/// Sets `logTcut_lo` and `logTcut_lim` on `handle`
/// (`do_net_set_logTcut`, `net/public/net_def.f90:593-606`).
pub fn do_net_set_log_tcut(
    handle: &mut NetHandle,
    log_tcut_lo: f64,
    log_tcut_lim: f64,
) -> Result<(), NetError> {
    handle.require_active("do_net_set_logTcut")?;
    handle.log_tcut_lo = log_tcut_lo;
    handle.log_tcut_lim = log_tcut_lim;
    if let Some(ref mut g) = handle.info {
        g.log_tcut_lo = log_tcut_lo;
        g.log_tcut_lim = log_tcut_lim;
    }
    Ok(())
}

/// Sets `logT_lo_eps_nuc_cancel` and `logT_hi_eps_nuc_cancel` on `handle`
/// (`do_net_set_eps_nuc_cancel`, `net/public/net_def.f90:609-623`).
pub fn do_net_set_eps_nuc_cancel(
    handle: &mut NetHandle,
    log_t_lo_eps_nuc_cancel: f64,
    log_t_hi_eps_nuc_cancel: f64,
) -> Result<(), NetError> {
    handle.require_active("do_net_set_eps_nuc_cancel")?;
    handle.log_t_lo_eps_nuc_cancel = log_t_lo_eps_nuc_cancel;
    handle.log_t_hi_eps_nuc_cancel = log_t_hi_eps_nuc_cancel;
    Ok(())
}

/// Public wrapper initializing a [`NetHandle`] definition
/// (`net_start_def`, `net/public/net_lib.f90:83-88`).
pub fn net_start_def(handle: &mut NetHandle) -> Result<(), NetError> {
    start_net_def(handle)
}

/// Public wrapper marking a single isotope active in `handle`
/// (`net_add_iso`, `net/public/net_lib.f90:121-127`).
pub fn net_add_iso(
    handle: &mut NetHandle,
    iso_id: usize,
) -> Result<(), NetError> {
    add_net_iso_inner(handle, iso_id)
}

/// Public wrapper marking multiple isotopes active in `handle`
/// (`net_add_isos`, `net/public/net_lib.f90:130-136`).
pub fn net_add_isos(
    handle: &mut NetHandle,
    iso_ids: &[usize],
) -> Result<(), NetError> {
    add_net_isos(handle, iso_ids)
}

/// Public wrapper removing a single isotope (and dependent reactions) from
/// `handle` (`net_remove_iso`, `net/public/net_lib.f90:139-145`).
pub fn net_remove_iso(
    handle: &mut NetHandle,
    iso_id: usize,
) -> Result<(), NetError> {
    remove_net_iso_inner(handle, iso_id)
}

/// Public wrapper removing multiple isotopes (and dependent reactions) from
/// `handle` (`net_remove_isos`, `net/public/net_lib.f90:148-154`).
pub fn net_remove_isos(
    handle: &mut NetHandle,
    iso_ids: &[usize],
) -> Result<(), NetError> {
    remove_net_isos(handle, iso_ids)
}

/// Public wrapper adding a single reaction ID to `handle`
/// (`net_add_reaction`, `net/public/net_lib.f90:157-163`).
pub fn net_add_reaction(
    handle: &mut NetHandle,
    reaction_id: usize,
) -> Result<(), NetError> {
    add_net_reaction_inner(handle, reaction_id)
}

/// Public wrapper adding multiple reaction IDs to `handle`
/// (`net_add_reactions`, `net/public/net_lib.f90:166-172`).
pub fn net_add_reactions(
    handle: &mut NetHandle,
    reaction_ids: &[usize],
) -> Result<(), NetError> {
    add_net_reactions(handle, reaction_ids)
}

/// Public wrapper removing a single reaction ID from `handle`
/// (`net_remove_reaction`, `net/public/net_lib.f90:175-181`).
pub fn net_remove_reaction(
    handle: &mut NetHandle,
    reaction_id: usize,
) -> Result<(), NetError> {
    remove_net_reaction_inner(handle, reaction_id)
}

/// Public wrapper removing multiple reaction IDs from `handle`
/// (`net_remove_reactions`, `net/public/net_lib.f90:184-190`).
pub fn net_remove_reactions(
    handle: &mut NetHandle,
    reaction_ids: &[usize],
) -> Result<(), NetError> {
    remove_net_reactions(handle, reaction_ids)
}

/// Public wrapper setting `fe56ec_fake_factor` and
/// `min_t_for_fe56ec_fake_factor`
/// (`net_set_fe56ec_fake_factor`, `net/public/net_lib.f90:294-304`).
pub fn net_set_fe56ec_fake_factor(
    handle: &mut NetHandle,
    fe56ec_fake_factor: f64,
    min_t_for_fe56ec_fake_factor: f64,
) -> Result<(), NetError> {
    do_net_set_fe56ec_fake_factor(
        handle,
        fe56ec_fake_factor,
        min_t_for_fe56ec_fake_factor,
    )
}

/// Public wrapper setting `logTcut_lo` and `logTcut_lim`
/// (`net_set_logTcut`, `net/public/net_lib.f90:307-316`).
pub fn net_set_log_tcut(
    handle: &mut NetHandle,
    log_tcut_lo: f64,
    log_tcut_lim: f64,
) -> Result<(), NetError> {
    do_net_set_log_tcut(handle, log_tcut_lo, log_tcut_lim)
}

/// Public wrapper setting `logT_lo_eps_nuc_cancel` and
/// `logT_hi_eps_nuc_cancel`
/// (`net_set_eps_nuc_cancel`, `net/public/net_lib.f90:319-327`).
pub fn net_set_eps_nuc_cancel(
    handle: &mut NetHandle,
    log_t_lo_eps_nuc_cancel: f64,
    log_t_hi_eps_nuc_cancel: f64,
) -> Result<(), NetError> {
    do_net_set_eps_nuc_cancel(
        handle,
        log_t_lo_eps_nuc_cancel,
        log_t_hi_eps_nuc_cancel,
    )
}

/// Returns total number of species in the current network
/// (`net_num_isos`, `net/public/net_lib.f90:357-369`).
pub fn net_num_isos(handle: &NetHandle) -> Result<usize, NetError> {
    handle.require_active("net_num_isos")?;
    Ok(handle
        .info
        .as_ref()
        .map_or(handle.chem_id.len(), |g| g.num_isos))
}

/// Returns total number of reactions in the current network
/// (`net_num_reactions`, `net/public/net_lib.f90:371-383`).
pub fn net_num_reactions(handle: &NetHandle) -> Result<usize, NetError> {
    handle.require_active("net_num_reactions")?;
    Ok(handle
        .info
        .as_ref()
        .map_or(handle.reaction_id.len(), |g| g.num_reactions))
}

/// Copies the `chem_id(1:num_isos)` mapping (`1..=num_isos` -> `1..=num_chem_isos`)
/// (`get_chem_id_table`, `net/public/net_lib.f90:385-405`).
pub fn get_chem_id_table(
    handle: &NetHandle,
    chem_id: &mut [usize],
) -> Result<(), NetError> {
    handle.require_active("get_chem_id_table")?;
    let src: &[usize] = handle
        .info
        .as_ref()
        .map_or(handle.chem_id.as_slice(), |g| g.chem_id.as_slice());
    if chem_id.len() != src.len() {
        return Err(NetError::InvalidReactionOrIso(format!(
            "get_chem_id_table: expected len {}, got {}",
            src.len(),
            chem_id.len()
        )));
    }
    chem_id.copy_from_slice(src);
    Ok(())
}

/// Copies the `net_iso(1:num_chem_isos)` mapping (`chem_id` -> net iso index
/// or `0`) (`get_net_iso_table`, `net/public/net_lib.f90:424-441`).
pub fn get_net_iso_table(
    handle: &NetHandle,
    net_iso_table: &mut [usize],
) -> Result<(), NetError> {
    handle.require_active("get_net_iso_table")?;
    let num_chem_isos = NuclideCatalog::builtin_ref().len();
    if net_iso_table.len() != num_chem_isos {
        return Err(NetError::InvalidReactionOrIso(format!(
            "get_net_iso_table: expected len {num_chem_isos}, got {}",
            net_iso_table.len()
        )));
    }
    let src = handle
        .info
        .as_ref()
        .map_or(handle.net_iso.as_slice(), |g| g.net_iso.as_slice());
    if src.len() <= num_chem_isos {
        return Err(NetError::ParseError(
            "get_net_iso_table: handle net_iso table not initialized"
                .to_string(),
        ));
    }
    net_iso_table.copy_from_slice(&src[1..=num_chem_isos]);
    Ok(())
}

/// Copies the `reaction_id(1:num_reactions)` mapping (`1..=num_reactions` ->
/// `rates` reaction ID)
/// (`get_reaction_id_table`, `net/public/net_lib.f90:462-485`).
pub fn get_reaction_id_table(
    handle: &NetHandle,
    reaction_id: &mut [usize],
) -> Result<(), NetError> {
    handle.require_active("get_reaction_id_table")?;
    if let Some(ref g) = handle.info {
        if reaction_id.len() != g.num_reactions {
            return Err(NetError::InvalidReactionOrIso(format!(
                "get_reaction_id_table: expected len {}, got {}",
                g.num_reactions,
                reaction_id.len()
            )));
        }
        for (dst, r) in reaction_id.iter_mut().zip(g.reactions.iter()) {
            *dst = r.id;
        }
        return Ok(());
    }
    if reaction_id.len() != handle.reaction_id.len() {
        return Err(NetError::InvalidReactionOrIso(format!(
            "get_reaction_id_table: expected len {}, got {}",
            handle.reaction_id.len(),
            reaction_id.len()
        )));
    }
    reaction_id.copy_from_slice(&handle.reaction_id);
    Ok(())
}

/// Copies the `net_reaction(1:rates_reaction_id_max)` mapping (`reaction_id`
/// -> net reaction index or `0`)
/// (`get_net_reaction_table`, `net/public/net_lib.f90:504-524`).
pub fn get_net_reaction_table(
    handle: &NetHandle,
    net_reaction_table: &mut [usize],
) -> Result<(), NetError> {
    handle.require_active("get_net_reaction_table")?;
    let max_id = RatesCatalog::builtin().reactions.len();
    if net_reaction_table.len() != max_id {
        return Err(NetError::InvalidReactionOrIso(format!(
            "get_net_reaction_table: expected len {max_id}, got {}",
            net_reaction_table.len()
        )));
    }
    net_reaction_table.fill(0);
    if let Some(ref g) = handle.info {
        for (pos, rxn) in g.reactions.iter().enumerate() {
            if rxn.id >= 1 && rxn.id <= max_id {
                net_reaction_table[rxn.id - 1] = pos + 1;
            }
        }
        return Ok(());
    }
    if handle.net_reaction.len() <= max_id {
        return Err(NetError::ParseError(
            "get_net_reaction_table: handle net_reaction table not initialized"
                .to_string(),
        ));
    }
    net_reaction_table.copy_from_slice(&handle.net_reaction[1..=max_id]);
    Ok(())
}

/// Public wrapper computing beta-decay neutrino average energy in MeV
/// (`eval_neutrino_Q`, `net/public/net_lib.f90:1170-1174`).
pub fn eval_neutrino_q(i1: usize, i2: usize) -> Result<f64, NetError> {
    neutrino_q(i1, i2)
}

/// Computes isotope mass excess quantity
/// `binding_energy(ci) - Z(ci)*del_Mp - N(ci)*del_Mn` in MeV
/// (`isoB`, `net/public/net_lib.f90:1178-1182`).
///
/// Guards 0 and out-of-range `chem_id` values with an explicit error rather
/// than out-of-bounds array indexing (`#169`, `#1322`).
pub fn iso_b(ci: usize) -> Result<f64, NetError> {
    let e = NuclideCatalog::builtin_ref().get_by_id(ci).ok_or_else(|| {
        NetError::InvalidReactionOrIso(format!(
            "invalid chem_id {ci} in isoB (#169, #1322)"
        ))
    })?;
    Ok(e.binding_energy - (e.z as f64) * DEL_MP - (e.n as f64) * DEL_MN)
}

/// Public wrapper cleaning a single zone's mass fractions in place
/// (`clean1` in `net/public/net_lib.f90:1201-1208`).
///
/// # Errors
/// Returns [`NetError::IntegrationError`] if `do_clean1` rejects the zone.
pub fn clean1(
    species: usize,
    xa: &mut [f64],
    max_sum_abs: f64,
    xsum_tol: f64,
) -> Result<(), NetError> {
    do_clean1(species, xa, 1, max_sum_abs, xsum_tol)
}

/// Public wrapper cleaning and renormalizing zone mass fractions over 1-based
/// zone range `nzlo..=nzhi` in column-major `xa` (`(species, nz)`)
/// (`clean_up_fractions` in `net/public/net_lib.f90:1185-1198`).
///
/// # Errors
/// Returns [`NetError::IntegrationError`] if bounds are invalid or any zone fails
/// [`do_clean1`].
pub fn clean_up_fractions(
    nzlo: usize,
    nzhi: usize,
    species: usize,
    nz: usize,
    xa: &mut [f64],
    max_sum_abs: f64,
    xsum_tol: f64,
) -> Result<(), NetError> {
    do_clean_up_fractions(nzlo, nzhi, species, nz, xa, max_sum_abs, xsum_tol)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_burner_callback_interfaces() {
        let mut dydt = [0.0_f64; 2];
        let mut derivs_cb =
            |x: f64, y: &[f64], out: &mut [f64], nvar: usize| {
                assert_eq!(nvar, 2);
                out[0] = -x * y[0];
                out[1] = x * y[1];
                Ok(())
            };
        burner_derivs_interface(&mut derivs_cb, 2.0, &[1.5, 3.0], &mut dydt, 2)
            .unwrap();
        assert_eq!(dydt, [-3.0, 6.0]);

        let mut dfdy = [0.0_f64; 4];
        let mut jakob_cb =
            |x: f64, _y: &[f64], jac: &mut [f64], nvar: usize| {
                assert_eq!(nvar, 2);
                jac[0] = -x;
                jac[3] = x;
                Ok(())
            };
        burner_jakob_interface(&mut jakob_cb, 2.0, &[1.5, 3.0], &mut dfdy, 2)
            .unwrap();
        assert_eq!(dfdy, [-2.0, 0.0, 0.0, 2.0]);

        let mut eos_cb = |_eos: i32,
                          sp: usize,
                          _cid: &[usize],
                          _niso: &[usize],
                          xa: &[f64],
                          rho: f64,
                          _lrho: f64,
                          temp: f64,
                          _ltemp: f64| {
            Ok(ConstDensityEosInfo {
                cv: (sp as f64) * xa[0],
                d_cv_dlnt: 0.1,
                eta: rho / temp,
                d_eta_dlnt: -0.2,
            })
        };
        let eos = get_eos_info_for_burn_at_const_density(
            &mut eos_cb,
            1,
            2,
            &[2, 7],
            &[0, 1],
            &[0.7, 0.3],
            1.0e2,
            2.0,
            1.0e7,
            7.0,
        )
        .unwrap();
        assert!((eos.cv - 1.4).abs() < 1e-15);

        let mut last_step = 0_usize;
        let mut sub_cb = |nstp: usize, _time: f64, _y: &[f64]| {
            last_step = nstp;
            Ok(())
        };
        burner_finish_substep(&mut sub_cb, 5, 10.0, &[0.5, 0.5]).unwrap();
        assert_eq!(last_step, 5);
    }

    #[test]
    fn test_approx21_sizes_and_check_balance() {
        assert_eq!(approx21_num_reactions(false), 116);
        assert_eq!(approx21_num_reactions(true), 117);
        assert_eq!(approx21_num_mesa_reactions(false), 93);
        assert_eq!(approx21_num_mesa_reactions(true), 94);
        assert_eq!(approx21_species(false), 21);
        assert_eq!(approx21_species(true), 22);

        let g = NetGeneralInfo::from_name("basic.net").unwrap();
        assert!(check_balance(&g, 1, 4.0, 4.0).is_ok());
        assert!(check_balance(&g, 1, 4.0, 4.0 + 5.0e-7).is_ok());
        assert!(check_balance(&g, 1, 4.0, 5.0).is_err());
    }

    #[test]
    fn test_net_handle_builder_and_table_queries() {
        net_init().unwrap();
        let nuclides = NuclideCatalog::builtin_ref();
        let rates = RatesCatalog::builtin();
        let ih1 = nuclides.get_nuclide_index("h1").unwrap();
        let ihe3 = nuclides.get_nuclide_index("he3").unwrap();
        let ihe4 = nuclides.get_nuclide_index("he4").unwrap();
        let ic12 = nuclides.get_nuclide_index("c12").unwrap();
        let ir3a = rates.reaction_id_by_name("r_he4_he4_he4_to_c12").unwrap();
        let irg3a = rates.reaction_id_by_name("r_c12_to_he4_he4_he4").unwrap();

        let mut handle = NetHandle::new();
        net_start_def(&mut handle).unwrap();
        net_add_iso(&mut handle, ih1).unwrap();
        net_add_isos(&mut handle, &[ihe3, ihe4, ic12]).unwrap();
        net_add_reaction(&mut handle, ir3a).unwrap();
        net_add_reactions(&mut handle, &[irg3a]).unwrap();
        net_remove_iso(&mut handle, ih1).unwrap();
        net_remove_isos(&mut handle, &[ihe3]).unwrap();
        net_remove_reaction(&mut handle, irg3a).unwrap();
        assert_eq!(handle.net_reaction[ir3a], 1);
        assert_eq!(handle.net_reaction[irg3a], 0);
        // Removing he4 automatically strips r_he4_he4_he4_to_c12
        net_remove_iso(&mut handle, ihe4).unwrap();
        assert_eq!(handle.net_reaction[ir3a], 0);
        net_add_isos(&mut handle, &[ihe4]).unwrap();
        net_add_reactions(&mut handle, &[ir3a, irg3a]).unwrap();
        net_remove_reactions(&mut handle, &[irg3a]).unwrap();

        assert!(net_add_iso(&mut handle, 0).is_err());
        assert!(net_remove_iso(&mut handle, 0).is_err());
        assert!(net_add_reaction(&mut handle, 0).is_err());

        handle.finish_def().unwrap();
        assert_eq!(net_num_isos(&handle).unwrap(), 2);
        assert_eq!(net_num_reactions(&handle).unwrap(), 1);

        let mut cids = vec![0; 2];
        get_chem_id_table(&handle, &mut cids).unwrap();
        assert_eq!(cids, vec![ihe4, ic12]);

        let mut net_iso = vec![0; nuclides.len()];
        get_net_iso_table(&handle, &mut net_iso).unwrap();
        assert_eq!(net_iso[ihe4 - 1], 1);
        assert_eq!(net_iso[ic12 - 1], 2);

        let mut rids = vec![0; 1];
        get_reaction_id_table(&handle, &mut rids).unwrap();
        assert_eq!(rids, vec![ir3a]);

        let mut net_rxn = vec![0; rates.reactions.len()];
        get_net_reaction_table(&handle, &mut net_rxn).unwrap();
        assert_eq!(net_rxn[ir3a - 1], 1);

        net_set_fe56ec_fake_factor(&mut handle, 2.0e-3, 2.5e9).unwrap();
        net_set_log_tcut(&mut handle, 5.4, 5.5).unwrap();
        net_set_eps_nuc_cancel(&mut handle, 9.3, 9.6).unwrap();
        assert_eq!(handle.fe56ec_fake_factor, 2.0e-3);
        assert_eq!(handle.min_t_for_fe56ec_fake_factor, 2.5e9);
        assert_eq!(handle.log_tcut_lo, 5.4);
        assert_eq!(handle.log_tcut_lim, 5.5);
        assert_eq!(handle.log_t_lo_eps_nuc_cancel, 9.3);
        assert_eq!(handle.log_t_hi_eps_nuc_cancel, 9.6);

        let g = NetGeneralInfo::from_name("basic.net").unwrap();
        let mut h_live = NetHandle::from_general_info(g);
        assert!(net_num_isos(&h_live).unwrap() > 0);
        net_set_log_tcut(&mut h_live, 5.5, 5.6).unwrap();
        assert_eq!(h_live.info.as_ref().unwrap().log_tcut_lo, 5.5);
    }

    #[test]
    fn test_neutrino_q_and_iso_b() {
        let nuclides = NuclideCatalog::builtin_ref();
        let in13 = nuclides.get_nuclide_index("n13").unwrap();
        let ic13 = nuclides.get_nuclide_index("c13").unwrap();
        let q1 = neutrino_q(in13, ic13).unwrap();
        let q2 = eval_neutrino_q(in13, ic13).unwrap();
        assert_eq!(q1, q2);
        assert!(q1.is_finite() && q1 > 0.0 && q1 < 1.0);
        assert!(neutrino_q(0, ic13).is_err());

        let ih1 = nuclides.get_nuclide_index("h1").unwrap();
        let e = nuclides.get_by_id(ih1).unwrap();
        let b = iso_b(ih1).unwrap();
        assert!((b + e.mass_excess).abs() < 1e-12);
        assert!(iso_b(0).is_err());
    }

    #[test]
    fn test_clean1_and_clean_up_fractions_match_fortran_semantics() {
        let mut z0 = [-0.0_f64, 0.25, 0.75];
        clean1(3, &mut z0, 10.0, 1.0e-2).unwrap();
        assert_eq!(z0[0].to_bits(), 1.0e-99_f64.to_bits());

        let mut z1 = [-0.0_f64, -1.0e-5, 0.25, 0.75, 1.25];
        clean1(5, &mut z1, 10.0, 1.0).unwrap();
        // `xsum = 0.25 + 0.75 + 1.0 + 2 * 1e-99 = 2.0` -> `1e-99 / 2.0`.
        let expected_floor = (1.0e-99_f64 / 2.0).to_bits();
        assert_eq!(z1[0].to_bits(), expected_floor);
        assert_eq!(z1[1].to_bits(), expected_floor);
        assert!((z1.iter().sum::<f64>() - 1.0).abs() < 1.0e-15);

        let mut bad_abs = [6.0, 6.0];
        assert!(clean1(2, &mut bad_abs, 10.0, 1.0).is_err());

        let mut nan_zone = [f64::NAN, 0.5];
        assert!(clean1(2, &mut nan_zone, 10.0, 1.0).is_err());
        // With max_sum_abs <= 1, upstream IEEE NaN < 1e-99 / > 1 / |NaN-1|>tol are false.
        clean1(2, &mut nan_zone, 1.0, 1.0e-2).unwrap();
        assert!(nan_zone[0].is_nan());

        let mut grid = [0.0, 0.5, 0.5, -0.2, 0.4, 0.6];
        clean_up_fractions(1, 2, 3, 2, &mut grid, 10.0, 0.5).unwrap();
        assert!((grid[0..3].iter().sum::<f64>() - 1.0).abs() < 1.0e-15);
        assert!((grid[3..6].iter().sum::<f64>() - 1.0).abs() < 1.0e-15);
        assert!(clean_up_fractions(0, 2, 3, 2, &mut grid, 10.0, 0.5).is_err());
    }
}
