// SPDX-License-Identifier: GPL-3.0-or-later
//! The compiled network as an engine [`Network`] provider.
//!
//! [`CompiledNetwork`] wraps a compiled network behind [`Provider`] over
//! [`ThermoBatch`] to [`NetOut`]: a [`CompiledNet`] (screening plan plus
//! reaction programs) for general networks, an [`A21Net`] (screening plan
//! plus flux program) for `approx21` networks (`#2228`); both share this
//! interface. Under an `exact` policy it evaluates with correctly rounded
//! math; under a `fast` policy it uses the polynomial `exp` and Newton
//! cube roots of [`PolyFast`]. The policy is picked from
//! `P::ARITHMETIC`, so any engine policy can call it.
//!
//! Borrowed from the frozen engine (labelled, `#2228`): the network
//! definition and its rate tables (`spyres-net`, `eval_raw_rates_from_tables`)
//! and, when the network has weak reactions, `get_weaklib_rates`; for
//! `approx21`, the rate preparation (`approx21_pa_pg_fractions`, the weak
//! and special rates; see [`crate::a21net`]).
//!
//! [`NetOut`] carries `d(dY/dt)/d ln T`, `d(dY/dt)/d ln rho`, `d eps/dY`
//! and the reaction neutrino loss (added in `#2222`), for both network
//! kinds; the energy categories are left out.
//!
//! As in the frozen network, the Jacobian is at fixed `abar` and `zbar`:
//! the composition dependence of screening is not in it.
//!
//! [`Network`]: spyres_next_engine::micro::Network

use std::sync::Arc;

use spyres_chem::{
    get_composition_info_from_props, NuclideCatalog, SpeciesProps,
};
use spyres_net::{NetGeneralInfo, ParsedNetDef};
use spyres_next_engine::error::MicroError;
use spyres_next_engine::micro::{
    BatchKey, BatchOutput, NetOut, Provider, ProviderKind, ThermoBatch,
    NUM_EPS_CATEGORIES,
};
use spyres_next_num::{Arithmetic, CostCounters, Exact, MathPolicy, WorkEvent};
use spyres_rates::RateTable1D;

use crate::a21::A21Balance;
use crate::a21net::{A21Net, A21Ws};
use crate::math::{NetMath, PolyFast};
use crate::net::{CompileError, CompiledNet, Semantics, Workspace};

const NAME: &str = "spyres-next-net";

/// MESA's default `max_abar_for_burning` (`star/defaults/controls.defaults`,
/// `199`).
pub const MAX_ABAR_DEFAULT: f64 = 199.0;

/// One species of the network, in network order.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeciesInfo {
    /// MESA isotope name (`"h1"`, `"he4"`, ...).
    pub name: String,
    /// Mass number `A` (dimensionless).
    pub a: f64,
    /// Charge number `Z` (dimensionless).
    pub z: f64,
    /// Atomic weight `W` (MESA's `chem_isos% W`, in atomic mass units).
    pub w: f64,
}

/// A compiled reaction network, usable as an engine `Network` provider.
#[derive(Debug)]
pub struct CompiledNetwork {
    net: Kind,
    ni: usize,
    nr: usize,
    props: SpeciesProps,
    species: Vec<SpeciesInfo>,
    rate_factors: Vec<f64>,
    /// MESA's `eps_nuc_factor` and `dxdt_nuc_factor` on the outputs
    /// ([`CompiledNetwork::set_output_factors`]); `[1, 1]` by default.
    out_factors: [f64; 2],
    /// MESA's `max_abar_for_burning`: a cell whose `abar` is above it is
    /// not burned ([`CompiledNetwork::set_max_abar_for_burning`]).
    max_abar: f64,
    /// Syntactically valid non-catalogue special rate handles kept aside
    /// before the frozen `spyres-net` constructor because they are absent
    /// from the active network (`rates/private/rates_initialize.f90:632-662`).
    /// Handles in the built-in catalogue that are absent from the net pass
    /// straight to frozen `spyres-net` with no effect and are not listed here.
    unused_special_rates: Vec<String>,
}

#[derive(Debug)]
enum Kind {
    General(Box<CompiledNet<'static>>),
    Approx21(Box<A21Net<'static>>),
}

/// Buffers for one evaluation, matching the network kind.
#[derive(Debug, Clone)]
pub enum NetWorkspace {
    /// For a general network.
    General(Box<Workspace>),
    /// For an `approx21` network.
    Approx21(Box<A21Ws>),
}

/// Per-caller buffers: reusing them changes speed, never results.
///
/// Besides the workspace, the hints keep each zone's last inputs and
/// outputs: a zone evaluated again with bitwise the same inputs (zone
/// index, composition, `ln T`, `ln rho`, `abar`, `zbar`) gets its stored
/// outputs back instead of a new evaluation (`#2228`).
#[derive(Debug, Default)]
pub struct NetHints {
    ws: Option<NetWorkspace>,
    memo: Vec<ZoneMemo>,
    key: Vec<u64>,
}

/// One zone's last batch inputs (as bits) and outputs.
#[derive(Debug, Clone, Default)]
struct ZoneMemo {
    key: Vec<u64>,
    eps: [f64; 3],
    eps_neu: f64,
    dydt: Vec<f64>,
    d_ln_t: Vec<f64>,
    d_ln_rho: Vec<f64>,
    d_eps_dy: Vec<f64>,
    jac: Vec<f64>,
    cats: [f64; NUM_EPS_CATEGORIES],
}

/// Full per-zone output of [`CompiledNetwork::eval_zone`], in the
/// engine's units and variables.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ZoneNet {
    /// Specific nuclear energy generation rate (erg g^-1 s^-1).
    pub eps_nuc: f64,
    /// `d eps_nuc / d ln rho` at fixed `ln T` and composition.
    pub d_eps_d_ln_rho: f64,
    /// `d eps_nuc / d ln T` at fixed `ln rho` and composition.
    pub d_eps_d_ln_t: f64,
    /// `d eps_nuc / d Y_j` (erg s^-1 mol^-1), length `n_species`.
    pub d_eps_dy: Vec<f64>,
    /// `dY_i/dt` (mol g^-1 s^-1).
    pub dydt: Vec<f64>,
    /// `d(dY_i/dt)/d ln rho`.
    pub d_dydt_d_ln_rho: Vec<f64>,
    /// `d(dY_i/dt)/d ln T`.
    pub d_dydt_d_ln_t: Vec<f64>,
    /// `d(dY_i/dt)/dY_j` (s^-1), column-major `n_species x n_species`.
    pub jac: Vec<f64>,
    /// Neutrino energy carried off by reactions (erg g^-1 s^-1).
    pub eps_neu_total: f64,
    /// `d eps_neu_total / dY_j` (erg s^-1 mol^-1) at fixed `T` and `rho`,
    /// length `n_species` (#2347).
    pub d_eps_neu_dy: Vec<f64>,
    /// Energy generation by reaction category (erg g^-1 s^-1), MESA's
    /// `eps_nuc_categories`, `pp` first.
    pub cats: [f64; NUM_EPS_CATEGORIES],
}

/// What a zone evaluation fills (#2228).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Fill {
    /// The energy outputs.
    Eps,
    /// `eps_nuc`, `dY/dt` and the Jacobian, for the composition solve.
    Compose,
    /// `dY/dt`, `eps_nuc` and `eps_neu_total`, for an integrator's
    /// right-hand side.
    Rates,
    /// Everything.
    Full,
}

/// Special weak-rate (`do_ecapture`) and Coulomb-screening controls from
/// `&star_job` (`star/defaults/star_job.defaults:2708-2797`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecialWeakRatesSpec {
    /// `special_weak_states_file`.
    pub states_file: String,
    /// `special_weak_transitions_file`.
    pub transitions_file: String,
    /// `ion_coulomb_corrections` (`'none'`, `'DGC1973'`, `'I1993'`, `'PCR2009'`).
    pub ion_coulomb: String,
    /// `electron_coulomb_corrections` (`'none'`, `'ThomasFermi'`, `'Itoh2002'`).
    pub electron_coulomb: String,
}

/// Validates `ion_coulomb_corrections` and `electron_coulomb_corrections`
/// against MESA's exact case-sensitive options (`rates_lib.f90:930-971`).
///
/// # Errors
/// When either option string is invalid.
pub fn validate_coulomb_options(
    ion: &str,
    electron: &str,
) -> Result<(), String> {
    spyres_rates::CoulombMuiOption::from_star_job_option(ion)
        .map_err(|e| e.to_string())?;
    spyres_rates::CoulombVsOption::from_star_job_option(electron)
        .map_err(|e| e.to_string())?;
    Ok(())
}

fn load_special_weak(
    spec: &SpecialWeakRatesSpec,
    search_dir: Option<&std::path::Path>,
) -> Result<Arc<spyres_rates::SpecialWeakRates>, CompileError> {
    let which_mui =
        spyres_rates::CoulombMuiOption::from_star_job_option(&spec.ion_coulomb)
            .map_err(|e| CompileError(e.to_string()))?;
    let which_vs = spyres_rates::CoulombVsOption::from_star_job_option(
        &spec.electron_coulomb,
    )
    .map_err(|e| CompileError(e.to_string()))?;
    let resolve = |f: &str| {
        let p = std::path::Path::new(f.trim_end());
        if p.is_relative() {
            if let Some(d) = search_dir {
                return d.join(p);
            }
        }
        p.to_path_buf()
    };
    let tables = spyres_rates::EcaptureTables::load_special_weak_files(
        resolve(&spec.states_file),
        resolve(&spec.transitions_file),
    )
    .map_err(|e| CompileError(e.to_string()))?;
    Ok(Arc::new(spyres_rates::SpecialWeakRates {
        tables,
        which_mui,
        which_vs,
    }))
}

/// Parses `net_name` and keeps aside any supplied raw rate table whose handle
/// is absent from both `parsed.active_reactions` and `RatesCatalog::builtin()`
/// yet accepted by `spyres_net::reaction_synth::parse_reaction_handle`,
/// matching MESA `rate_from_file` (`rates/private/rates_initialize.f90:632-662`)
/// without editing the frozen crate.
///
/// Everything else — handles in the active net, handles in the built-in
/// catalogue (including reverse-partner overrides), and invalid / unparseable
/// handles — passes straight to frozen
/// `NetGeneralInfo::from_parsed_with_rate_overrides` untouched (errors
/// included). A handle in the built-in catalogue that is absent from the net
/// is accepted by frozen `spyres-net` with no effect and is not named in
/// `run.txt`.
fn build_net_with_rate_tables(
    net_name: &str,
    search_dir: Option<&std::path::Path>,
    tables: &[(String, Arc<RateTable1D>)],
) -> Result<(NetGeneralInfo, Vec<String>), CompileError> {
    let parsed = ParsedNetDef::parse_from_name_or_dir(net_name, search_dir)
        .map_err(|e| CompileError(e.to_string()))?;
    let cat = spyres_rates::RatesCatalog::builtin();
    let mut passed = Vec::with_capacity(tables.len());
    let mut kept_aside = Vec::new();
    for (name, tbl) in tables {
        let trimmed = name.trim();
        if !trimmed.is_empty()
            && !parsed.active_reactions.contains_key(trimmed)
            && cat.reaction_id_by_name(trimmed).is_none()
            && spyres_net::reaction_synth::parse_reaction_handle(trimmed)
                .is_ok()
        {
            if !kept_aside.iter().any(|u: &String| u == trimmed) {
                kept_aside.push(trimmed.to_owned());
            }
        } else {
            passed.push((name.clone(), Arc::clone(tbl)));
        }
    }
    let g = NetGeneralInfo::from_parsed_with_rate_overrides(parsed, &passed)
        .map_err(|e| CompileError(e.to_string()))?;
    Ok((g, kept_aside))
}

impl CompiledNetwork {
    /// As [`CompiledNetwork::from_name_with_table_files`], optionally
    /// attaching `special_weak_rates` (`do_ecapture`, `use_special_weak_rates`)
    /// and its Coulomb corrections. Delegates to
    /// [`CompiledNetwork::from_name_in_dir_with_local_rates`] with
    /// `rate_tables_dir = None`.
    ///
    /// # Errors
    /// As [`CompiledNetwork::from_name_in_dir_with_local_rates`].
    pub fn from_name_in_dir_with_special_weak(
        net_name: &str,
        files: &[(String, String)],
        search_dir: Option<&std::path::Path>,
        balance: A21Balance,
        special_weak: Option<&SpecialWeakRatesSpec>,
    ) -> Result<Self, CompileError> {
        Self::from_name_in_dir_with_local_rates(
            net_name,
            files,
            search_dir,
            None,
            balance,
            special_weak,
        )
    }

    /// As [`CompiledNetwork::from_name_with_table_files`], also supporting a
    /// local `rate_tables_dir` (`rate_list.txt` and `weak_rate_list.txt`) and
    /// `special_weak_rates` (`use_special_weak_rates`), mirroring frozen
    /// `crates/spyres-star/src/micro/micro.rs:355-425, 520-555`.
    ///
    /// Keeps the cached `NetImage` path only when `files`, `rate_tables_dir`
    /// overrides, `special_weak`, and local `weak_rate_list.txt` are all
    /// absent.
    ///
    /// # Errors
    /// As [`CompiledNetwork::from_name_with_table_files`], or when a local
    /// rate list, weak table list, Coulomb option, or special weak file fails.
    pub fn from_name_in_dir_with_local_rates(
        net_name: &str,
        files: &[(String, String)],
        search_dir: Option<&std::path::Path>,
        rate_tables_dir: Option<&std::path::Path>,
        balance: A21Balance,
        special_weak: Option<&SpecialWeakRatesSpec>,
    ) -> Result<Self, CompileError> {
        use std::path::Path;
        let run_dir = search_dir.unwrap_or_else(|| Path::new("."));
        let rate_list = rate_tables_dir
            .map(|r| r.join("rate_list.txt"))
            .filter(|p| p.is_file());
        let weak_list = rate_tables_dir
            .map(|r| r.join("weak_rate_list.txt"))
            .filter(|p| p.is_file());

        let mut tables: Vec<(String, Arc<RateTable1D>)> = Vec::new();
        if let (Some(rdir), Some(list)) = (rate_tables_dir, rate_list.as_ref())
        {
            let to_err = |e: spyres_rates::RatesError| {
                CompileError(format!(
                    "rate_tables_dir '{}': {e}",
                    rdir.display()
                ))
            };
            for (rate_name, fname) in
                spyres_rates::user_tables::read_rate_list(list)
                    .map_err(to_err)?
            {
                if rate_name.trim().is_empty() || fname.trim().is_empty() {
                    continue;
                }
                let path = spyres_rates::user_tables::resolve_rate_table_file(
                    fname.trim(),
                    run_dir,
                    rdir,
                )
                .map_err(to_err)?;
                let table = RateTable1D::from_file(&path).map_err(to_err)?;
                tables.push((rate_name, Arc::new(table)));
            }
        }
        for (rxn, file) in files {
            let t = match (rate_tables_dir, rate_list.is_some()) {
                (Some(rdir), true) => {
                    let path =
                        spyres_rates::user_tables::resolve_rate_table_file(
                            file.trim(),
                            run_dir,
                            rdir,
                        )
                        .map_err(|e| {
                            CompileError(format!(
                                "filename_of_special_rate '{file}' for \
                                 '{rxn}': {e}"
                            ))
                        })?;
                    RateTable1D::from_file(&path)
                }
                _ => RateTable1D::resolve_and_load(file, search_dir),
            }
            .map_err(|e| {
                CompileError(format!(
                    "filename_of_special_rate '{file}' for '{rxn}': {e}"
                ))
            })?;
            tables.push((rxn.clone(), Arc::new(t)));
        }

        let has_local_weak_list = weak_list.is_some();
        if tables.is_empty() && special_weak.is_none() && !has_local_weak_list {
            return Self::from_name_in_dir_with_tables(
                net_name, search_dir, &tables, balance,
            );
        }

        let (mut g, unused) =
            build_net_with_rate_tables(net_name, search_dir, &tables)?;
        if let Some(sw_spec) = special_weak {
            let sw = load_special_weak(sw_spec, search_dir)?;
            g.special_weak_rates = Some(sw);
        }
        if let (Some(rdir), Some(list)) = (rate_tables_dir, weak_list.as_ref())
        {
            let weak_tables =
                spyres_rates::user_tables::load_user_weak_tables(list, rdir)
                    .map_err(|e| {
                        CompileError(format!(
                            "failed to load user weak tables from '{}': {e}",
                            rdir.display()
                        ))
                    })?;
            let weak_tables: Vec<Arc<spyres_rates::WeakTable>> =
                weak_tables.into_iter().map(Arc::new).collect();
            g.set_local_weak_tables(&weak_tables);
        }
        let mut net = Self::new_with(Arc::new(g), balance)?;
        net.unused_special_rates = unused;
        Ok(net)
    }

    /// Loads the MESA network file `net_name` (for example `"basic.net"`)
    /// from the installed data and compiles it.
    ///
    /// # Errors
    /// When the file cannot be loaded or the network uses a feature the
    /// prototype does not compile (`use_3a_fl87` outside `approx21`,
    /// reaclib kinds other than plain reactions).
    pub fn from_name(net_name: &str) -> Result<Self, CompileError> {
        Self::from_name_with(net_name, A21Balance::default())
    }

    /// As [`CompiledNetwork::from_name`], with the He4 balance of an
    /// `approx21` network (#526; ignored by other networks).
    ///
    /// # Errors
    /// As [`CompiledNetwork::from_name`].
    pub fn from_name_with(
        net_name: &str,
        balance: A21Balance,
    ) -> Result<Self, CompileError> {
        // The derived image when there is one (`crate::store`), else the
        // frozen definition.
        if let Some(im) = crate::store::image(net_name) {
            return Self::new_with(Arc::clone(&im.g), balance);
        }
        let g = NetGeneralInfo::from_name(net_name)
            .map_err(|e| CompileError(e.to_string()))?;
        Self::new_with(Arc::new(g), balance)
    }

    /// Compiles a loaded network definition.
    ///
    /// # Errors
    /// As [`CompiledNetwork::from_name`].
    pub fn new(g: Arc<NetGeneralInfo>) -> Result<Self, CompileError> {
        Self::new_with(g, A21Balance::default())
    }

    /// As [`CompiledNetwork::new`], with the He4 balance of an `approx21`
    /// network (#526; ignored by other networks).
    ///
    /// # Errors
    /// As [`CompiledNetwork::from_name`].
    pub fn new_with(
        g: Arc<NetGeneralInfo>,
        balance: A21Balance,
    ) -> Result<Self, CompileError> {
        let cat = NuclideCatalog::builtin_ref();
        let props = SpeciesProps::from_catalog(cat, &g.chem_id)
            .map_err(|e| CompileError(e.to_string()))?;
        let species = g
            .chem_id
            .iter()
            .enumerate()
            .map(|(i, &cid)| SpeciesInfo {
                name: cat
                    .get_by_id(cid)
                    .map_or_else(String::new, |n| n.name.clone()),
                a: props.a[i],
                z: props.z[i],
                w: props.w[i],
            })
            .collect();
        let (ni, nr) = (g.num_isos, g.num_reactions);
        let rate_factors = vec![1.0; nr];
        // Pair constants are compiled once with correctly rounded math for
        // both policies.
        let net = if g.doing_approx21 {
            Kind::Approx21(Box::new(A21Net::compile_shared::<Exact>(
                g,
                Semantics::Consistent,
                balance,
            )?))
        } else {
            Kind::General(Box::new(CompiledNet::compile_shared::<Exact>(g)?))
        };
        Ok(Self {
            net,
            ni,
            nr,
            props,
            species,
            rate_factors,
            out_factors: [1.0, 1.0],
            max_abar: MAX_ABAR_DEFAULT,
            unused_special_rates: Vec::new(),
        })
    }

    /// Syntactically valid non-catalogue special rate handles
    /// (`filename_of_special_rate` or local `rate_list.txt`) kept aside
    /// before the frozen `spyres-net` constructor because they are absent
    /// from the active network (`rates/private/rates_initialize.f90:632-662`).
    /// A handle in the built-in catalogue that is absent from the net passes
    /// straight to frozen `spyres-net` with no effect and is not listed here.
    #[must_use]
    pub fn unused_special_rates(&self) -> &[String] {
        &self.unused_special_rates
    }

    /// Whether weak rates come from the network's image (#2228).
    #[must_use]
    pub fn uses_image(&self) -> bool {
        matches!(&self.net, Kind::General(n) if n.uses_image())
    }

    /// The species in network order: the order of `ThermoBatch::x` rows
    /// and of every species index in the output.
    #[must_use]
    pub fn species(&self) -> &[SpeciesInfo] {
        &self.species
    }

    /// Number of species.
    #[must_use]
    pub fn n_species(&self) -> usize {
        self.ni
    }

    /// Whether the network is an `approx21` network.
    #[must_use]
    pub fn is_approx21(&self) -> bool {
        matches!(self.net, Kind::Approx21(_))
    }

    /// The He4 balance of an `approx21` network (#526); `None` for other
    /// networks.
    #[must_use]
    pub fn a21_balance(&self) -> Option<A21Balance> {
        match &self.net {
            Kind::Approx21(n) => Some(n.balance()),
            Kind::General(_) => None,
        }
    }

    /// Sets the strong-rate cut in `log10 T`: strong rates are zero at or
    /// below `lo` and taper smoothly up to `lim` (MESA's
    /// `net_set_logTcut`, `net/public/net_def.f90:595-606`). A star sets
    /// it from its controls `net_logTcut_lo` and `net_logTcut_lim`
    /// unconditionally (`star/private/net.f90:741`), so their default `-1`
    /// turns the cut off; without a call the network's own cut applies
    /// (`net_def.f90:402-403`).
    pub fn set_log_tcut(&mut self, lo: f64, lim: f64) {
        match &mut self.net {
            Kind::General(n) => n.set_log_tcut(lo, lim),
            Kind::Approx21(n) => n.set_log_tcut(lo, lim),
        }
    }

    /// Sets MESA's `eps_nuc_factor` and `dxdt_nuc_factor`
    /// (`star/private/net.f90:365-378`): every evaluation multiplies
    /// `eps_nuc`, its `ln T`, `ln rho` and composition partials and the
    /// categories by `eps`, and `dY/dt`, its partials and the Jacobian by
    /// `dxdt`; the reaction neutrino loss is left as it is. With both `0`
    /// the network is not evaluated and every output is `0`, the
    /// reaction neutrino loss included (`net.f90:59-76`, `:180`). The
    /// default `[1, 1]` multiplies nothing.
    pub fn set_output_factors(&mut self, eps: f64, dxdt: f64) {
        self.out_factors = [eps, dxdt];
    }

    /// MESA's `eps_nuc_factor` and `dxdt_nuc_factor`
    /// ([`CompiledNetwork::set_output_factors`]).
    #[must_use]
    pub fn output_factors(&self) -> [f64; 2] {
        self.out_factors
    }

    /// Screening mode evaluated by the active network's compiled screening
    /// plan (derived from the evaluator rather than hardcoded at receipt time).
    #[must_use]
    pub const fn screening_mode(&self) -> spyres_rates::ScreeningMode {
        match &self.net {
            Kind::General(n) => n.screening_mode(),
            Kind::Approx21(n) => n.screening_mode(),
        }
    }

    /// Sets the network's screening mode (`Chugunov` or `Extended`).
    ///
    /// # Errors
    /// Returns an error if `mode` is unsupported on the active network (e.g.
    /// `Extended` on `approx21`).
    pub fn set_screening_mode(
        &mut self,
        mode: spyres_rates::ScreeningMode,
    ) -> Result<(), CompileError> {
        match &mut self.net {
            Kind::General(n) => n.set_screening_mode(mode),
            Kind::Approx21(n) => n.set_screening_mode(mode),
        }
    }

    /// MESA control string matching [`Self::screening_mode`].
    #[must_use]
    pub const fn screening_mode_name(&self) -> &'static str {
        match self.screening_mode() {
            spyres_rates::ScreeningMode::Chugunov => "chugunov",
            spyres_rates::ScreeningMode::Extended => "extended",
            spyres_rates::ScreeningMode::Salpeter => "salpeter",
            spyres_rates::ScreeningMode::NoScreening => "none",
        }
    }

    /// Sets MESA's `use_3a_fl87` (`star_job`, `star/private/net.f90:685`):
    /// triple alpha from Fushiki and Lamb (1987) in place of the network's
    /// rate, in every evaluation path ([`crate::net::CompiledNet::set_use_3a_fl87`],
    /// [`crate::a21net::A21Net::set_use_3a_fl87`]).
    ///
    /// # Errors
    /// On, a network without triple alpha, He4 or C12.
    pub fn set_use_3a_fl87(&mut self, on: bool) -> Result<(), CompileError> {
        match &mut self.net {
            Kind::General(n) => n.set_use_3a_fl87(on),
            Kind::Approx21(n) => {
                n.set_use_3a_fl87(on);
                Ok(())
            }
        }
    }

    /// Disables plasma screening (`F_sc = 1`, zero partials) when `on`
    /// (`other_screening` returning unscreened rates).
    pub fn set_no_screening(&mut self, on: bool) {
        match &mut self.net {
            Kind::General(n) => n.set_no_screening(on),
            Kind::Approx21(n) => n.set_no_screening(on),
        }
    }

    /// Sets MESA's `max_abar_for_burning` (default
    /// [`MAX_ABAR_DEFAULT`]): a cell whose `abar` is above it is not
    /// evaluated, and every output is `0`, the reaction neutrino loss
    /// included (`star/private/net.f90:168-182`).
    pub fn set_max_abar_for_burning(&mut self, v: f64) {
        self.max_abar = v;
    }

    /// MESA's `max_abar_for_burning`
    /// ([`CompiledNetwork::set_max_abar_for_burning`]).
    #[must_use]
    pub fn max_abar_for_burning(&self) -> f64 {
        self.max_abar
    }

    /// Whether a cell of mean mass number `abar` is not burned: both
    /// output factors `0`, or `abar` above `max_abar_for_burning`
    /// (`star/private/net.f90:59`, `:180-181`).
    #[allow(clippy::float_cmp)] // MESA tests exactly 0
    #[must_use]
    pub fn skips(&self, abar: f64) -> bool {
        self.skips_lim(abar, true)
    }

    /// [`CompiledNetwork::skips`], with the `abar` limit tested only when
    /// `lim` (the split burn's integrator tests it once, before it starts,
    /// [`crate::split_burn::SplitBurner::burn_from`]).
    #[allow(clippy::float_cmp)] // MESA tests exactly 0
    fn skips_lim(&self, abar: f64, lim: bool) -> bool {
        self.out_factors == [0.0, 0.0] || (lim && abar > self.max_abar)
    }

    /// Whether an output factor is not `1` (`net.f90:366`, `:374`).
    #[allow(clippy::float_cmp)] // MESA tests exactly 1
    fn scaled(&self) -> bool {
        self.out_factors != [1.0, 1.0]
    }

    /// Multiplies the energy outputs by `eps_nuc_factor`
    /// (`star/private/net.f90:366-372`).
    fn scale_eps(
        &self,
        eps: &mut [f64; 3],
        d_eps_dy: &mut [f64],
        cats: &mut [f64; NUM_EPS_CATEGORIES],
    ) {
        #[allow(clippy::float_cmp)] // MESA tests exactly 1
        if self.out_factors[0] != 1.0 {
            let f = self.out_factors[0];
            for v in eps.iter_mut().chain(d_eps_dy).chain(cats.iter_mut()) {
                *v *= f;
            }
        }
    }

    /// The `dxdt_nuc_factor` of `dY/dt` and its partials, or `None` at
    /// `1` (`star/private/net.f90:374-379`).
    #[allow(clippy::float_cmp)] // MESA tests exactly 1
    fn dxdt_factor(&self) -> Option<f64> {
        (self.out_factors[1] != 1.0).then_some(self.out_factors[1])
    }

    /// Sets the fake Fe56 electron-capture factor and its threshold
    /// temperature (K) of an `approx21` network, as a star sets them on
    /// its network handle unconditionally (`star/private/net.f90:747-748`,
    /// from `fe56ec_fake_factor`, `min_T_for_fe56ec_fake_factor`; star
    /// defaults `1d-7`, `3d9`). Without a call the definition's values,
    /// the net module's `1d-4` and `3d9`, apply. Other networks have no
    /// fake capture and ignore it.
    pub fn set_fe56ec(&mut self, factor: f64, min_t: f64) {
        if let Kind::Approx21(n) = &mut self.net {
            n.set_fe56ec(factor, min_t);
        }
    }

    /// The fake Fe56 electron-capture factor and threshold (K) in use
    /// ([`CompiledNetwork::set_fe56ec`]).
    #[must_use]
    pub fn fe56ec(&self) -> (f64, f64) {
        match &self.net {
            Kind::Approx21(n) => n.fe56ec(),
            Kind::General(n) => {
                let g = n.general_info();
                (g.fe56ec_fake_factor, g.min_t_for_fe56ec_fake_factor)
            }
        }
    }

    /// Sets `max_safe_logT_for_rates`, the `log10 T` above which the
    /// tabulated rates of both network kinds are taken at that value with
    /// no temperature derivative (`rates/private/rates_support.f90:96-100,
    /// 135-137`); without a call the network's own value, MESA's default
    /// 10, applies.
    pub fn set_max_safe_logt(&mut self, v: f64) {
        match &mut self.net {
            Kind::General(n) => n.set_max_safe_logt(v),
            Kind::Approx21(n) => n.set_max_safe_logt(v),
        }
    }

    /// The strong-rate cut `(lo, lim)` in `log10 T`
    /// ([`CompiledNetwork::set_log_tcut`]).
    #[must_use]
    pub fn log_tcut(&self) -> (f64, f64) {
        match &self.net {
            Kind::General(n) => n.log_tcut(),
            Kind::Approx21(n) => n.log_tcut(),
        }
    }

    /// Sets per-reaction rate multipliers (MESA `rate_factors`), in the
    /// network's reaction order. Default: all `1`.
    ///
    /// # Errors
    /// When the length is not the number of reactions.
    pub fn set_rate_factors(
        &mut self,
        f: Vec<f64>,
    ) -> Result<(), CompileError> {
        if f.len() != self.nr {
            return Err(CompileError(format!(
                "{} rate factors for {} reactions",
                f.len(),
                self.nr
            )));
        }
        self.rate_factors = f;
        Ok(())
    }

    /// `max_safe_logT_for_rates` ([`CompiledNetwork::set_max_safe_logt`]).
    #[must_use]
    pub fn max_safe_logt(&self) -> f64 {
        match &self.net {
            Kind::General(n) => n.max_safe_logt(),
            Kind::Approx21(n) => n.max_safe_logt(),
        }
    }

    /// Per-reaction rate multipliers (MESA `rate_factors`), in the
    /// network's reaction order.
    #[must_use]
    pub fn rate_factors(&self) -> &[f64] {
        &self.rate_factors
    }

    /// The network definition.
    #[must_use]
    pub fn general_info(&self) -> &NetGeneralInfo {
        match &self.net {
            Kind::General(n) => n.general_info(),
            Kind::Approx21(n) => n.general_info(),
        }
    }

    /// Loads `net_name` with the case's special rate tables, borrowed
    /// from the frozen construction (labelled, `#2225`): each
    /// `(reaction, table)` replaces that reaction's raw rate table, and a
    /// reverse reaction follows it by detailed balance, as MESA's
    /// `read_rates_from_files` (`rates/public/rates_lib.f90:135-150`,
    /// called at `star/private/net.f90:735`) and `rate_from_file` do. No
    /// network image is used for such a network. Without tables, as
    /// [`CompiledNetwork::from_name_with`].
    ///
    /// # Errors
    /// As [`CompiledNetwork::from_name`], or when a table names a reaction
    /// that is neither in the network nor in MESA's reaction catalogue.
    pub fn from_name_with_tables(
        net_name: &str,
        tables: &[(String, Arc<RateTable1D>)],
        balance: A21Balance,
    ) -> Result<Self, CompileError> {
        if tables.is_empty() {
            return Self::from_name_with(net_name, balance);
        }
        let (g, unused) = build_net_with_rate_tables(net_name, None, tables)?;
        let mut net = Self::new_with(Arc::new(g), balance)?;
        net.unused_special_rates = unused;
        Ok(net)
    }

    /// As [`CompiledNetwork::from_name_with_tables`], loading each table
    /// file as MESA's `get_interp_table` opens it: in `search_dir` (the
    /// case's work directory) first, then in the rate tables of the rates
    /// data (`rates/private/raw_rates.f90:946-958`, the frozen
    /// `RateTable1D::resolve_and_load`), and reading the network file from
    /// `search_dir` first ([`CompiledNetwork::from_name_in_dir_with_tables`]).
    /// A case that sets `rate_tables_dir` is not handled here.
    ///
    /// # Errors
    /// As [`CompiledNetwork::from_name_with_tables`], or when a file cannot
    /// be found or read.
    pub fn from_name_with_table_files(
        net_name: &str,
        files: &[(String, String)],
        search_dir: Option<&std::path::Path>,
        balance: A21Balance,
    ) -> Result<Self, CompileError> {
        let mut tables = Vec::with_capacity(files.len());
        for (rxn, file) in files {
            let t = RateTable1D::resolve_and_load(file, search_dir).map_err(
                |e| {
                    CompileError(format!(
                        "filename_of_special_rate '{file}' for '{rxn}': {e}"
                    ))
                },
            )?;
            tables.push((rxn.clone(), Arc::new(t)));
        }
        Self::from_name_in_dir_with_tables(
            net_name, search_dir, &tables, balance,
        )
    }

    /// As [`CompiledNetwork::from_name_with_tables`], reading the network
    /// file as MESA's `do_read_net_file` does
    /// (`net/private/net_initialize.f90:286-302`, the frozen parser at
    /// `spyres-net` `parser.rs:134-162`): `<dir>/<file>`, then
    /// `<dir>/nets/<file>`, then the bundled networks, where `dir` is the
    /// case's work directory. A local file wins over a bundled network of
    /// the same name. The network image is used only when no table is
    /// given and nothing in `dir` overrides the bundled files
    /// ([`crate::store::work_dir_override`]). Without `dir`, as
    /// [`CompiledNetwork::from_name_with_tables`] (files relative to the
    /// process's working directory).
    ///
    /// # Errors
    /// As [`CompiledNetwork::from_name_with_tables`].
    pub fn from_name_in_dir_with_tables(
        net_name: &str,
        dir: Option<&std::path::Path>,
        tables: &[(String, Arc<RateTable1D>)],
        balance: A21Balance,
    ) -> Result<Self, CompileError> {
        let Some(dir) = dir else {
            return Self::from_name_with_tables(net_name, tables, balance);
        };
        if tables.is_empty() {
            let opts = crate::store::StoreOptions {
                work_dir: dir.to_path_buf(),
                ..crate::store::StoreOptions::from_env()
            };
            if let Some(im) = crate::store::image_with(net_name, &opts) {
                return Self::new_with(Arc::clone(&im.g), balance);
            }
        }
        let (g, unused) =
            build_net_with_rate_tables(net_name, Some(dir), tables)?;
        let mut net = Self::new_with(Arc::new(g), balance)?;
        net.unused_special_rates = unused;
        Ok(net)
    }

    /// Sets MESA's special rate factors: `rate_factors` is `1` except at
    /// each named reaction, as `set_rate_factors`
    /// (`star/job/run_star_support.f90:1493, 1506-1523`) sets it. The
    /// factor multiplies that reaction's raw rate alone
    /// (`eval_using_rate_tables`, `rates/public/rates_lib.f90:770`, from
    /// `net/private/net_eval.f90:608-611`, one factor per reaction); a
    /// reverse reaction is a reaction of its own and keeps factor `1`.
    ///
    /// # Errors
    /// When a named reaction is not in the network, where MESA stops the
    /// run (`run_star_support.f90:1510-1517, 1525`).
    pub fn set_special_rate_factors(
        &mut self,
        factors: &[(String, f64)],
    ) -> Result<(), CompileError> {
        let mut f = vec![1.0; self.nr];
        let mut missing = Vec::new();
        for (name, fac) in factors {
            match self.general_info().reaction_index_by_name(name) {
                Some(j) if j >= 1 && j <= self.nr => f[j - 1] = *fac,
                _ => missing.push(name.trim().to_owned()),
            }
        }
        if !missing.is_empty() {
            return Err(CompileError(format!(
                "reaction_for_special_factor not in the network: {}",
                missing.join(", ")
            )));
        }
        self.set_rate_factors(f)
    }

    /// Whether the evaluation reads the degeneracy `eta`: an `approx21`
    /// network (its free-nucleon captures,
    /// `net/private/net_approx21.f90:302`) or one with special weak rates.
    #[must_use]
    pub fn reads_eta(&self) -> bool {
        match &self.net {
            Kind::Approx21(_) => true,
            Kind::General(n) => n.general_info().special_weak_rates.is_some(),
        }
    }

    /// Fresh buffers for [`CompiledNetwork::eval_zone`].
    #[must_use]
    pub fn workspace(&self) -> NetWorkspace {
        match &self.net {
            Kind::General(n) => NetWorkspace::General(Box::new(n.workspace())),
            Kind::Approx21(n) => {
                NetWorkspace::Approx21(Box::new(n.workspace()))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_ws<P: MathPolicy>(
        &self,
        ws: &mut NetWorkspace,
        x: &[f64],
        ln_rho: f64,
        ln_t: f64,
        abar: f64,
        zbar: f64,
        eta: [f64; 3],
    ) -> Result<(f64, f64), CompileError> {
        self.eval_ws_mode::<P>(ws, x, ln_rho, ln_t, abar, zbar, eta, Fill::Full)
    }

    /// As `eval_ws`; an `approx21` network fills only the energy outputs
    /// with [`Fill::Eps`] ([`A21Net::eval_eps`]) and what the composition
    /// solve reads with [`Fill::Compose`] ([`A21Net::eval_compose`]).
    #[allow(clippy::too_many_arguments)]
    fn eval_ws_mode<P: MathPolicy>(
        &self,
        ws: &mut NetWorkspace,
        x: &[f64],
        ln_rho: f64,
        ln_t: f64,
        abar: f64,
        zbar: f64,
        eta: [f64; 3],
        fill: Fill,
    ) -> Result<(f64, f64), CompileError> {
        self.eval_ws_pre::<P>(
            ws, x, ln_rho, ln_t, abar, zbar, eta, fill, None, true,
        )
    }

    /// [`CompiledNetwork::eval_ws_mode`] with `(z2bar, ye)` of `x` given
    /// (`pre`, from `get_composition_info_from_props` on this network's
    /// species, the same values) or formed here (`None`).
    #[allow(clippy::too_many_arguments)]
    fn eval_ws_pre<P: MathPolicy>(
        &self,
        ws: &mut NetWorkspace,
        x: &[f64],
        ln_rho: f64,
        ln_t: f64,
        abar: f64,
        zbar: f64,
        eta: [f64; 3],
        fill: Fill,
        pre: Option<(f64, f64)>,
        lim: bool,
    ) -> Result<(f64, f64), CompileError> {
        if self.skips_lim(abar, lim) {
            // Not evaluated (`net.f90:59`, `:180-181`); the writers give 0.
            return Ok((Exact::exp(ln_t), Exact::exp(ln_rho)));
        }
        match P::ARITHMETIC {
            Arithmetic::Exact => self.eval_with::<Exact>(
                ws, x, ln_rho, ln_t, abar, zbar, eta, fill, pre,
            ),
            Arithmetic::Fast => self.eval_with::<PolyFast>(
                ws, x, ln_rho, ln_t, abar, zbar, eta, fill, pre,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_with<Q: NetMath>(
        &self,
        ws: &mut NetWorkspace,
        x: &[f64],
        ln_rho: f64,
        ln_t: f64,
        abar: f64,
        zbar: f64,
        eta: [f64; 3],
        fill: Fill,
        pre: Option<(f64, f64)>,
    ) -> Result<(f64, f64), CompileError> {
        let (z2bar, ye) = pre.unwrap_or_else(|| {
            let c = get_composition_info_from_props(&self.props, x, true);
            (c.z2bar, c.ye)
        });
        let t = Exact::exp(ln_t);
        let rho = Exact::exp(ln_rho);
        let ln10 = spyres_const::LN10;
        match (&self.net, ws) {
            (Kind::General(n), NetWorkspace::General(w))
                if fill == Fill::Rates =>
            {
                n.eval_rates::<Q>(
                    w,
                    x,
                    t,
                    ln_t / ln10,
                    rho,
                    ln_rho / ln10,
                    abar,
                    zbar,
                    z2bar,
                    ye,
                    eta,
                    &self.rate_factors,
                )
            }
            (Kind::General(n), NetWorkspace::General(w)) => n.eval::<Q>(
                w,
                x,
                t,
                ln_t / ln10,
                rho,
                ln_rho / ln10,
                abar,
                zbar,
                z2bar,
                ye,
                eta,
                &self.rate_factors,
            ),
            (Kind::Approx21(n), NetWorkspace::Approx21(w))
                if fill == Fill::Compose =>
            {
                n.eval_compose::<Q>(
                    w,
                    x,
                    t,
                    ln_t / ln10,
                    rho,
                    abar,
                    zbar,
                    ye,
                    eta,
                    &self.rate_factors,
                )
            }
            (Kind::Approx21(n), NetWorkspace::Approx21(w))
                if fill == Fill::Full =>
            {
                n.eval::<Q>(
                    w,
                    x,
                    t,
                    ln_t / ln10,
                    rho,
                    abar,
                    zbar,
                    ye,
                    eta,
                    &self.rate_factors,
                )
            }
            (Kind::Approx21(n), NetWorkspace::Approx21(w))
                if fill == Fill::Rates =>
            {
                n.eval_rates::<Q>(
                    w,
                    x,
                    t,
                    ln_t / ln10,
                    rho,
                    abar,
                    zbar,
                    ye,
                    eta,
                    &self.rate_factors,
                )
            }
            (Kind::Approx21(n), NetWorkspace::Approx21(w)) => n.eval_eps::<Q>(
                w,
                x,
                t,
                ln_t / ln10,
                rho,
                abar,
                zbar,
                ye,
                eta,
                &self.rate_factors,
            ),
            _ => Err(CompileError(
                "workspace from a different network kind".into(),
            )),
        }?;
        Ok((t, rho))
    }

    /// Writes the outputs of the last evaluation of `ws` for zone `k` of
    /// `n` zones: `eps` (value, d/d ln T, d/d ln rho), `dydt` species-major
    /// (`[i * n + k]`), the column-major Jacobian block, and optionally the
    /// extras of [`ZoneNet`].
    #[allow(clippy::too_many_arguments)]
    fn write(
        &self,
        ws: &NetWorkspace,
        skip: bool,
        (t, rho): (f64, f64),
        eps: &mut [f64; 3],
        dydt: &mut [f64],
        k: usize,
        n: usize,
        jac: &mut [f64],
        extra: Option<&mut ZoneNet>,
    ) {
        let ni = self.ni;
        if skip {
            *eps = [0.0; 3];
            for i in 0..ni {
                dydt[i * n + k] = 0.0;
            }
            jac[..ni * ni].fill(0.0);
            if let Some(z) = extra {
                z.eps_neu_total = 0.0;
                z.d_eps_neu_dy.clear();
                z.d_eps_neu_dy.resize(ni, 0.0);
                z.cats = [0.0; NUM_EPS_CATEGORIES];
                z.d_eps_dy[..ni].fill(0.0);
                z.d_dydt_d_ln_t[..ni].fill(0.0);
                z.d_dydt_d_ln_rho[..ni].fill(0.0);
            }
            return;
        }
        let mut extra = extra;
        self.write_raw(
            ws,
            (t, rho),
            eps,
            dydt,
            k,
            n,
            jac,
            extra.as_deref_mut(),
        );
        if !self.scaled() {
            return;
        }
        let mut no_cats = [0.0; NUM_EPS_CATEGORIES];
        match extra.as_deref_mut() {
            Some(z) => self.scale_eps(eps, &mut z.d_eps_dy, &mut z.cats),
            None => self.scale_eps(eps, &mut [], &mut no_cats),
        }
        if let Some(f) = self.dxdt_factor() {
            for i in 0..ni {
                dydt[i * n + k] *= f;
            }
            for v in &mut jac[..ni * ni] {
                *v *= f;
            }
            if let Some(z) = extra {
                for v in
                    z.d_dydt_d_ln_t.iter_mut().chain(&mut z.d_dydt_d_ln_rho)
                {
                    *v *= f;
                }
            }
        }
    }

    /// [`CompiledNetwork::write`] before the output factors.
    #[allow(clippy::too_many_arguments)]
    fn write_raw(
        &self,
        ws: &NetWorkspace,
        (t, rho): (f64, f64),
        eps: &mut [f64; 3],
        dydt: &mut [f64],
        k: usize,
        n: usize,
        jac: &mut [f64],
        extra: Option<&mut ZoneNet>,
    ) {
        let ni = self.ni;
        let a = &self.props.a;
        match (&self.net, ws) {
            (Kind::General(net), NetWorkspace::General(w)) => {
                let o = &w.out;
                *eps = [o.eps_nuc, o.d_eps_nuc_dt * t, o.d_eps_nuc_drho * rho];
                let (dy, jm) = net.molar(w);
                for i in 0..ni {
                    dydt[i * n + k] = dy[i][0];
                    for j in 0..ni {
                        jac[j * ni + i] = jm[i * ni + j];
                    }
                }
                if let Some(z) = extra {
                    z.eps_neu_total = o.eps_neu_total;
                    z.d_eps_neu_dy.clone_from(&o.d_eps_neu_dy);
                    z.cats = o.cats;
                    for j in 0..ni {
                        z.d_eps_dy[j] = o.d_eps_nuc_dx[j] * a[j];
                        z.d_dydt_d_ln_t[j] = dy[j][1] * t;
                        z.d_dydt_d_ln_rho[j] = dy[j][2] * rho;
                    }
                }
            }
            (Kind::Approx21(_), NetWorkspace::Approx21(w)) => {
                *eps = [w.eps_nuc, w.d_eps_nuc_dt * t, w.d_eps_nuc_drho * rho];
                let (dy, dt, dr, jm) = w.molar();
                for i in 0..ni {
                    dydt[i * n + k] = dy[i];
                    for j in 0..ni {
                        jac[j * ni + i] = jm[i * ni + j];
                    }
                }
                if let Some(z) = extra {
                    z.eps_neu_total = w.eps_neu;
                    z.d_eps_neu_dy.clone_from(&w.d_eps_neu_dy);
                    z.cats = w.cats;
                    for j in 0..ni {
                        z.d_eps_dy[j] = w.d_eps_nuc_dx[j] * a[j];
                        z.d_dydt_d_ln_t[j] = dt[j] * t;
                        z.d_dydt_d_ln_rho[j] = dr[j] * rho;
                    }
                }
            }
            _ => unreachable!("eval_ws checked the workspace kind"),
        }
    }

    /// The energy outputs of the last evaluation of `ws`: `eps` (value,
    /// d/d ln T, d/d ln rho), the reaction neutrino loss and the
    /// categories, as [`CompiledNetwork::write`] forms them.
    fn write_eps(
        &self,
        ws: &NetWorkspace,
        skip: bool,
        t_rho: (f64, f64),
    ) -> ([f64; 3], f64, [f64; NUM_EPS_CATEGORIES]) {
        if skip {
            return ([0.0; 3], 0.0, [0.0; NUM_EPS_CATEGORIES]);
        }
        let (mut eps, neu, mut cats) = Self::write_eps_raw(ws, t_rho);
        self.scale_eps(&mut eps, &mut [], &mut cats);
        (eps, neu, cats)
    }

    /// [`CompiledNetwork::write_eps`] before the output factors.
    fn write_eps_raw(
        ws: &NetWorkspace,
        (t, rho): (f64, f64),
    ) -> ([f64; 3], f64, [f64; NUM_EPS_CATEGORIES]) {
        match ws {
            NetWorkspace::General(w) => {
                let o = &w.out;
                (
                    [o.eps_nuc, o.d_eps_nuc_dt * t, o.d_eps_nuc_drho * rho],
                    o.eps_neu_total,
                    o.cats,
                )
            }
            NetWorkspace::Approx21(w) => (
                [w.eps_nuc, w.d_eps_nuc_dt * t, w.d_eps_nuc_drho * rho],
                w.eps_neu,
                w.cats,
            ),
        }
    }

    /// Evaluates one zone with every output, including the `ln T` and
    /// `ln rho` partials of `dY/dt` that [`NetOut`] has no field for.
    ///
    /// `x` are mass fractions in network order; `abar`, `zbar` must
    /// describe the same composition. `eta = [eta, d eta/d ln rho,
    /// d eta/d ln T]` is the electron degeneracy of the equation of state
    /// at the same state (MESA's `s% eta(k)`, `star/private/net.f90:249`).
    ///
    /// # Errors
    /// When the frozen rate tables or weak rates fail.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_zone<P: MathPolicy>(
        &self,
        ws: &mut NetWorkspace,
        x: &[f64],
        ln_rho: f64,
        ln_t: f64,
        abar: f64,
        zbar: f64,
        eta: [f64; 3],
        out: &mut ZoneNet,
    ) -> Result<(), CompileError> {
        self.eval_zone_lim::<P>(ws, x, ln_rho, ln_t, abar, zbar, eta, out, true)
    }

    /// [`CompiledNetwork::eval_zone`], with the `abar` limit tested only
    /// when `lim` ([`CompiledNetwork::skips_lim`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_zone_lim<P: MathPolicy>(
        &self,
        ws: &mut NetWorkspace,
        x: &[f64],
        ln_rho: f64,
        ln_t: f64,
        abar: f64,
        zbar: f64,
        eta: [f64; 3],
        out: &mut ZoneNet,
        lim: bool,
    ) -> Result<(), CompileError> {
        let skip = self.skips_lim(abar, lim);
        let t_rho = self.eval_ws_pre::<P>(
            ws,
            x,
            ln_rho,
            ln_t,
            abar,
            zbar,
            eta,
            Fill::Full,
            None,
            lim,
        )?;
        let n = self.ni;
        out.d_eps_dy.resize(n, 0.0);
        out.dydt.resize(n, 0.0);
        out.d_dydt_d_ln_t.resize(n, 0.0);
        out.d_dydt_d_ln_rho.resize(n, 0.0);
        out.jac.resize(n * n, 0.0);
        let mut eps = [0.0; 3];
        let (mut dydt, mut jac) =
            (std::mem::take(&mut out.dydt), std::mem::take(&mut out.jac));
        self.write(
            ws,
            skip,
            t_rho,
            &mut eps,
            &mut dydt,
            0,
            1,
            &mut jac,
            Some(out),
        );
        (out.dydt, out.jac) = (dydt, jac);
        [out.eps_nuc, out.d_eps_d_ln_t, out.d_eps_d_ln_rho] = eps;
        Ok(())
    }

    /// The species properties the network forms composition moments
    /// from.
    #[must_use]
    pub fn species_props(&self) -> &SpeciesProps {
        &self.props
    }

    /// As [`CompiledNetwork::eval_zone`], but fills only `dydt`, `eps_nuc`
    /// and `eps_neu_total` of `out`, what an integrator's right-hand side
    /// reads, with the same bits (#2228); its other fields are left as
    /// they were in release builds and set to `NaN` in debug builds. A
    /// general network leaves out its Jacobian, `d eps / dY` and the `T`
    /// and `rho` partials ([`CompiledNet::eval_rates`]); an `approx21`
    /// network forms its values alone ([`A21Net::eval_rates`]). With
    /// output factors other than `1`
    /// ([`CompiledNetwork::set_output_factors`]) it is
    /// [`CompiledNetwork::eval_zone`].
    ///
    /// # Errors
    /// As [`CompiledNetwork::eval_zone`].
    #[allow(clippy::too_many_arguments)]
    pub fn eval_zone_rates<P: MathPolicy>(
        &self,
        ws: &mut NetWorkspace,
        x: &[f64],
        ln_rho: f64,
        ln_t: f64,
        abar: f64,
        zbar: f64,
        eta: [f64; 3],
        out: &mut ZoneNet,
    ) -> Result<(), CompileError> {
        self.eval_zone_rates_pre::<P>(
            ws, x, ln_rho, ln_t, abar, zbar, eta, None, out,
        )
    }

    /// As [`CompiledNetwork::eval_zone_rates`], with the caller's `z2bar`
    /// and `ye` of `x` (`pre`), formed as this network forms them
    /// (`get_composition_info_from_props` on the species of
    /// [`CompiledNetwork::species_props`], partials skipped), so that the
    /// composition moments are not formed twice; the same bits. With
    /// output factors other than `1` it is [`CompiledNetwork::eval_zone`].
    ///
    /// # Errors
    /// As [`CompiledNetwork::eval_zone`].
    #[allow(clippy::too_many_arguments)]
    pub fn eval_zone_rates_pre<P: MathPolicy>(
        &self,
        ws: &mut NetWorkspace,
        x: &[f64],
        ln_rho: f64,
        ln_t: f64,
        abar: f64,
        zbar: f64,
        eta: [f64; 3],
        pre: Option<(f64, f64)>,
        out: &mut ZoneNet,
    ) -> Result<(), CompileError> {
        self.eval_zone_rates_pre_lim::<P>(
            ws, x, ln_rho, ln_t, abar, zbar, eta, pre, out, true,
        )
    }

    /// [`CompiledNetwork::eval_zone_rates_pre`], with the `abar` limit
    /// tested only when `lim` ([`CompiledNetwork::skips_lim`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_zone_rates_pre_lim<P: MathPolicy>(
        &self,
        ws: &mut NetWorkspace,
        x: &[f64],
        ln_rho: f64,
        ln_t: f64,
        abar: f64,
        zbar: f64,
        eta: [f64; 3],
        pre: Option<(f64, f64)>,
        out: &mut ZoneNet,
        lim: bool,
    ) -> Result<(), CompileError> {
        if self.scaled() || self.skips_lim(abar, lim) {
            // The output factors and the skip act in `write`: the full
            // evaluation.
            return self.eval_zone_lim::<P>(
                ws, x, ln_rho, ln_t, abar, zbar, eta, out, lim,
            );
        }
        self.eval_ws_pre::<P>(
            ws,
            x,
            ln_rho,
            ln_t,
            abar,
            zbar,
            eta,
            Fill::Rates,
            pre,
            lim,
        )?;
        let n = self.ni;
        out.dydt.resize(n, 0.0);
        match (&self.net, &*ws) {
            (Kind::General(net), NetWorkspace::General(w)) => {
                let (dy, _) = net.molar(w);
                for i in 0..n {
                    out.dydt[i] = dy[i][0];
                }
                out.eps_nuc = w.out.eps_nuc;
                out.eps_neu_total = w.out.eps_neu_total;
            }
            (Kind::Approx21(_), NetWorkspace::Approx21(w)) => {
                let (dy, _, _, _) = w.molar();
                out.dydt.copy_from_slice(&dy[..n]);
                out.eps_nuc = w.eps_nuc;
                out.eps_neu_total = w.eps_neu;
            }
            _ => unreachable!("eval_ws checked the workspace kind"),
        }
        // Debug builds mark the fields this evaluation does not form, so
        // that a reader of them fails at once in the tests.
        if cfg!(debug_assertions) {
            out.d_eps_d_ln_rho = f64::NAN;
            out.d_eps_d_ln_t = f64::NAN;
            out.cats = [f64::NAN; NUM_EPS_CATEGORIES];
            for v in [
                &mut out.d_eps_dy,
                &mut out.d_dydt_d_ln_rho,
                &mut out.d_dydt_d_ln_t,
                &mut out.d_eps_neu_dy,
            ] {
                v.clear();
                v.resize(n, f64::NAN);
            }
            out.jac.clear();
            out.jac.resize(n * n, f64::NAN);
        }
        Ok(())
    }

    /// Summed absolute reaction heat `sum |r_i * q_i|` (erg g^-1 s^-1) of
    /// the last evaluation in `ws` (for `STAR_BURN_ROW=compose` binding
    /// fallback).
    #[must_use]
    pub fn gross_eps(&self, ws: &NetWorkspace, ln_t: f64) -> f64 {
        let raw = match (&self.net, ws) {
            (Kind::General(net), NetWorkspace::General(w)) => net.gross_eps(w),
            (Kind::Approx21(net), NetWorkspace::Approx21(w)) => {
                net.gross(w, ln_t.exp()).1
            }
            _ => unreachable!("eval_ws checked the workspace kind"),
        };
        raw * self.out_factors[0].abs()
    }

    /// As [`CompiledNetwork::eval_zone`], but fills only `eps_nuc`, `dydt`
    /// and `jac` of `out`, the outputs the composition solve reads, with
    /// the same bits (#2228); its other fields are left as they were in
    /// release builds and set to `NaN` in debug builds. An
    /// `approx21` network with `Consistent` semantics forms only these
    /// ([`A21Net::eval_compose`]); other networks, and output factors
    /// other than `1`, evaluate everything.
    ///
    /// # Errors
    /// As [`CompiledNetwork::eval_zone`].
    #[allow(clippy::too_many_arguments)]
    pub fn eval_zone_compose<P: MathPolicy>(
        &self,
        ws: &mut NetWorkspace,
        x: &[f64],
        ln_rho: f64,
        ln_t: f64,
        abar: f64,
        zbar: f64,
        eta: [f64; 3],
        out: &mut ZoneNet,
    ) -> Result<(), CompileError> {
        if !matches!(ws, NetWorkspace::Approx21(_))
            || self.scaled()
            || self.skips(abar)
        {
            return self
                .eval_zone::<P>(ws, x, ln_rho, ln_t, abar, zbar, eta, out);
        }
        self.eval_ws_mode::<P>(
            ws,
            x,
            ln_rho,
            ln_t,
            abar,
            zbar,
            eta,
            Fill::Compose,
        )?;
        let NetWorkspace::Approx21(w) = ws else {
            unreachable!("checked above")
        };
        let n = self.ni;
        out.dydt.resize(n, 0.0);
        out.jac.resize(n * n, 0.0);
        out.eps_nuc = w.eps_nuc;
        out.eps_neu_total = w.eps_neu;
        // Debug builds mark the fields this evaluation does not form, so
        // that a reader of them fails at once in the tests.
        if cfg!(debug_assertions) {
            out.d_eps_d_ln_rho = f64::NAN;
            out.d_eps_d_ln_t = f64::NAN;
            out.cats = [f64::NAN; NUM_EPS_CATEGORIES];
            for v in [
                &mut out.d_eps_dy,
                &mut out.d_dydt_d_ln_rho,
                &mut out.d_dydt_d_ln_t,
            ] {
                v.clear();
                v.resize(n, f64::NAN);
            }
        }
        let (dy, _, _, jm) = w.molar();
        for i in 0..n {
            out.dydt[i] = dy[i];
            for j in 0..n {
                out.jac[j * n + i] = jm[i * n + j];
            }
        }
        Ok(())
    }
}

/// Zone `k`'s degeneracy from `input` (#2205). A network that reads it
/// (`approx21`, or special weak rates) fails on a batch without it.
fn batch_eta(
    net: &CompiledNetwork,
    input: &ThermoBatch,
    k: usize,
) -> Result<[f64; 3], MicroError> {
    match input.eta.get(k) {
        Some(e) => Ok(*e),
        None if !net.reads_eta() => Ok([0.0; 3]),
        None => Err(MicroError::Oracle {
            provider: NAME,
            message: format!(
                "zone {}: the network reads the degeneracy eta and the \
                 batch carries none",
                input.first_zone + k
            ),
        }),
    }
}

impl<P: MathPolicy> Provider<P> for CompiledNetwork {
    type Input = ThermoBatch;
    type Output = NetOut;
    type Hints = NetHints;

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
        out: &mut NetOut,
        hints: &mut NetHints,
        work: &mut CostCounters,
    ) -> Result<(), MicroError> {
        input.check(NAME)?;
        let ni = self.ni;
        if input.x.n_species() != ni {
            return Err(MicroError::Shape { provider: NAME });
        }
        let n = input.len();
        out.n_species = ni;
        out.resize(n);
        let NetHints { ws, memo, key } = hints;
        let ws = ws.get_or_insert_with(|| self.workspace());
        if memo.len() < n {
            memo.resize_with(n, ZoneMemo::default);
        }
        let mut x = vec![0.0; ni];
        let mut zn = ZoneNet {
            d_eps_dy: vec![0.0; ni],
            d_dydt_d_ln_t: vec![0.0; ni],
            d_dydt_d_ln_rho: vec![0.0; ni],
            ..ZoneNet::default()
        };
        for k in 0..n {
            for (s, v) in x.iter_mut().enumerate() {
                *v = input.x.get(s, k);
            }
            let (ln_rho, ln_t) = (input.ln_rho[k], input.ln_t[k]);
            if !(ln_rho.is_finite() && ln_t.is_finite()) {
                return Err(MicroError::OutOfDomain {
                    provider: NAME,
                    zone: input.first_zone + k,
                });
            }
            key.clear();
            key.push((input.first_zone + k) as u64);
            key.extend(x.iter().map(|v| v.to_bits()));
            let eta = batch_eta(self, input, k)?;
            key.extend([
                ln_t.to_bits(),
                ln_rho.to_bits(),
                input.abar[k].to_bits(),
                input.zbar[k].to_bits(),
            ]);
            key.extend(eta.map(f64::to_bits));
            let mz = &mut memo[k];
            if mz.key == *key {
                out.eps_nuc.val[k] = mz.eps[0];
                out.eps_nuc.d_ln_t[k] = mz.eps[1];
                out.eps_nuc.d_ln_rho[k] = mz.eps[2];
                out.eps_neu_nuc[k] = mz.eps_neu;
                out.eps_cats
                    [k * NUM_EPS_CATEGORIES..(k + 1) * NUM_EPS_CATEGORIES]
                    .copy_from_slice(&mz.cats);
                for j in 0..ni {
                    out.dydt[j * n + k] = mz.dydt[j];
                    out.d_eps_dy[j * n + k] = mz.d_eps_dy[j];
                    out.d_dydt_d_ln_t[j * n + k] = mz.d_ln_t[j];
                    out.d_dydt_d_ln_rho[j * n + k] = mz.d_ln_rho[j];
                }
                out.jac[k * ni * ni..(k + 1) * ni * ni]
                    .copy_from_slice(&mz.jac);
                continue;
            }
            let t_rho = self
                .eval_ws::<P>(
                    ws,
                    &x,
                    ln_rho,
                    ln_t,
                    input.abar[k],
                    input.zbar[k],
                    eta,
                )
                .map_err(|e| MicroError::Oracle {
                    provider: NAME,
                    message: e.0,
                })?;
            let mut eps = [0.0; 3];
            self.write(
                ws,
                self.skips(input.abar[k]),
                t_rho,
                &mut eps,
                &mut out.dydt,
                k,
                n,
                &mut out.jac[k * ni * ni..(k + 1) * ni * ni],
                Some(&mut zn),
            );
            out.eps_neu_nuc[k] = zn.eps_neu_total;
            out.eps_cats[k * NUM_EPS_CATEGORIES..(k + 1) * NUM_EPS_CATEGORIES]
                .copy_from_slice(&zn.cats);
            for j in 0..ni {
                out.d_eps_dy[j * n + k] = zn.d_eps_dy[j];
                out.d_dydt_d_ln_t[j * n + k] = zn.d_dydt_d_ln_t[j];
                out.d_dydt_d_ln_rho[j * n + k] = zn.d_dydt_d_ln_rho[j];
            }
            out.eps_nuc.val[k] = eps[0];
            out.eps_nuc.d_ln_t[k] = eps[1];
            out.eps_nuc.d_ln_rho[k] = eps[2];
            mz.key.clone_from(key);
            mz.eps = eps;
            mz.eps_neu = zn.eps_neu_total;
            mz.cats = zn.cats;
            mz.dydt.clear();
            mz.dydt.extend((0..ni).map(|j| out.dydt[j * n + k]));
            mz.d_eps_dy.clone_from(&zn.d_eps_dy);
            mz.d_ln_t.clone_from(&zn.d_dydt_d_ln_t);
            mz.d_ln_rho.clone_from(&zn.d_dydt_d_ln_rho);
            mz.jac.clear();
            mz.jac
                .extend_from_slice(&out.jac[k * ni * ni..(k + 1) * ni * ni]);
        }
        work.record(WorkEvent::ProviderZones, n as u64);
        Ok(())
    }
}

/// The network as the structure reads it (#2228): a provider that fills
/// only the energy outputs of [`NetOut`] (`eps_nuc` with its `ln T` and
/// `ln rho` partials, `eps_neu_nuc`, `eps_cats`) and returns
/// `n_species = 0`, so the abundance rates, their partials, the Jacobian
/// and `d eps/dY` are empty. Each filled entry is the bit pattern
/// [`CompiledNetwork`] gives for the same zone.
#[derive(Debug, Clone)]
pub struct EpsOnly(pub Arc<CompiledNetwork>);

impl<P: MathPolicy> Provider<P> for EpsOnly {
    type Input = ThermoBatch;
    type Output = NetOut;
    type Hints = NetHints;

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
        out: &mut NetOut,
        hints: &mut NetHints,
        work: &mut CostCounters,
    ) -> Result<(), MicroError> {
        let net = &*self.0;
        input.check(NAME)?;
        let ni = net.ni;
        if input.x.n_species() != ni {
            return Err(MicroError::Shape { provider: NAME });
        }
        let n = input.len();
        out.n_species = 0;
        out.resize(n);
        let NetHints { ws, memo, key } = hints;
        let ws = ws.get_or_insert_with(|| net.workspace());
        if memo.len() < n {
            memo.resize_with(n, ZoneMemo::default);
        }
        let mut x = vec![0.0; ni];
        let w = NUM_EPS_CATEGORIES;
        for k in 0..n {
            for (s, v) in x.iter_mut().enumerate() {
                *v = input.x.get(s, k);
            }
            let (ln_rho, ln_t) = (input.ln_rho[k], input.ln_t[k]);
            if !(ln_rho.is_finite() && ln_t.is_finite()) {
                return Err(MicroError::OutOfDomain {
                    provider: NAME,
                    zone: input.first_zone + k,
                });
            }
            key.clear();
            key.push((input.first_zone + k) as u64);
            key.extend(x.iter().map(|v| v.to_bits()));
            let eta = batch_eta(net, input, k)?;
            key.extend([
                ln_t.to_bits(),
                ln_rho.to_bits(),
                input.abar[k].to_bits(),
                input.zbar[k].to_bits(),
            ]);
            key.extend(eta.map(f64::to_bits));
            let mz = &mut memo[k];
            if mz.key != *key {
                let t_rho = net
                    .eval_ws_mode::<P>(
                        ws,
                        &x,
                        ln_rho,
                        ln_t,
                        input.abar[k],
                        input.zbar[k],
                        eta,
                        Fill::Eps,
                    )
                    .map_err(|e| MicroError::Oracle {
                        provider: NAME,
                        message: e.0,
                    })?;
                (mz.eps, mz.eps_neu, mz.cats) =
                    net.write_eps(ws, net.skips(input.abar[k]), t_rho);
                mz.key.clone_from(key);
            }
            out.eps_nuc.val[k] = mz.eps[0];
            out.eps_nuc.d_ln_t[k] = mz.eps[1];
            out.eps_nuc.d_ln_rho[k] = mz.eps[2];
            out.eps_neu_nuc[k] = mz.eps_neu;
            out.eps_cats[k * w..(k + 1) * w].copy_from_slice(&mz.cats);
        }
        work.record(WorkEvent::ProviderZones, n as u64);
        Ok(())
    }
}
