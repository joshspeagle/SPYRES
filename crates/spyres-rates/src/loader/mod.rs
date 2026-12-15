// SPDX-License-Identifier: GPL-3.0-or-later
//! The nuclear reaction rate catalog, built once per process from MESA's own
//! `data/rates_data` files (the `rates_data` data bundle) by the faithful
//! `rates_init` port ([`default_rates_state`]).

mod ecapture;
mod from_state;

use std::collections::HashMap;
use std::sync::OnceLock;

use spyres_chem::NuclideCatalog;
use spyres_interp1d::CubicCoeffs;

pub use ecapture::EcaptureTables;
pub use from_state::{catalog_from_data_dir, default_rates_state};

use crate::raw_rates::eval_interp_rate_table;
use crate::types::{RatesError, ReaclibTerm, ReactionInfo};

/// A 2D tabulated weak reaction table (`weakreactions.tables` or `S13_r_be7_wk_li7.h5`).
#[derive(Debug, Clone)]
pub struct WeakTable {
    /// 1-based `WeakTable` index (`1..=463`).
    pub id: usize,
    /// 1-based reactant `chem_id`.
    pub lhs_id: u16,
    /// 1-based product `chem_id`.
    pub rhs_id: u16,
    /// Reactant isotope name.
    pub lhs_name: String,
    /// Product isotope name.
    pub rhs_name: String,
    /// Total nuclear $Q$-value $\Delta M_{\mathrm{lhs}} - \Delta M_{\mathrm{rhs}}$ ($\mathrm{MeV}$).
    pub q_tot: f64,
    /// $T_9$ grid (`len = nt9`).
    pub t9s: Vec<f64>,
    /// $\log_{10}(\rho Y_e)$ grid (`len = nlye`).
    pub lyerhos: Vec<f64>,
    /// Flattened `(nt9, nlye)` $\log_{10} \lambda_{\mathrm{decay}}$ table.
    pub ldecay: Vec<f64>,
    /// Flattened `(nt9, nlye)` $\log_{10} \lambda_{\mathrm{capture}}$ table.
    pub lcapture: Vec<f64>,
    /// Flattened `(nt9, nlye)` $\log_{10} \epsilon_\nu$ table.
    pub lneutrino: Vec<f64>,
}

/// A 2D dense Suzuki et al. (2016) `sd`-shell weak reaction table (`Suzuki2016.h5`).
#[derive(Debug, Clone)]
pub struct SuzukiTable {
    /// 1-based reactant `chem_id`.
    pub lhs_id: u16,
    /// 1-based product `chem_id`.
    pub rhs_id: u16,
    /// Total nuclear $Q$-value ($\mathrm{MeV}$).
    pub q_tot: f64,
    /// $\log_{10} T$ grid.
    pub logts: Vec<f64>,
    /// $\log_{10}(\rho Y_e)$ grid.
    pub lyerhos: Vec<f64>,
    /// Whether the `decay` dataset group is present.
    pub has_decay: bool,
    /// Whether the `capture` dataset group is present.
    pub has_capture: bool,
    /// Flattened `(nlogt, nlye)` $\log_{10} \lambda_{\mathrm{decay}}$ table.
    pub decay_rate: Vec<f64>,
    /// Flattened `(nlogt, nlye)` $\log_{10} \epsilon_{\nu,\mathrm{decay}}$ table.
    pub decay_nu: Vec<f64>,
    /// Flattened `(nlogt, nlye)` $\log_{10} \lambda_{\mathrm{capture}}$ table.
    pub capture_rate: Vec<f64>,
    /// Flattened `(nlogt, nlye)` $\log_{10} \epsilon_{\nu,\mathrm{capture}}$ table.
    pub capture_nu: Vec<f64>,
}

/// Complete lazily initialized nuclear rates catalog.
#[derive(Debug)]
pub struct RatesCatalog {
    /// All 316 reaction metadata entries (`1..=316`, 0-indexed `0..316`).
    pub reactions: Vec<ReactionInfo>,
    reaction_by_name: HashMap<String, usize>,
    rate_tables: HashMap<usize, (Vec<f64>, Vec<CubicCoeffs>)>,
    reaclib_handles: HashMap<String, (bool, Vec<ReaclibTerm>)>,
    weak_info: HashMap<(u16, u16), (f64, f64)>,
    /// All 463 weak tables in MESA order (`1..=463`).
    pub weak_tables: Vec<WeakTable>,
    weak_pair_map: HashMap<(String, String), usize>,
    suzuki_pair_map: HashMap<(String, String), SuzukiTable>,
    reaclib_index: ReaclibIndex,
}

/// The `reaclib_rates` dictionaries the lazily filled caches of
/// `rates/private/raw_rates.f90:1032-1120` are filled from (#1656).
#[derive(Debug, Default)]
pub(crate) struct ReaclibIndex {
    /// `reaclib_reverse(handle)` (`rates/public/rates_def.f90:986-993`).
    pub(crate) reverse_index: HashMap<String, usize>,
    /// `do_reaclib_indices_for_reaction(handle)`
    /// (`rates/private/reaclib_eval.f90:239-267`).
    pub(crate) forward_range: HashMap<String, (usize, usize)>,
    /// `reaclib_rates% reaction_handle(1:)`.
    pub(crate) handle_at: Vec<String>,
}

static CATALOG: OnceLock<Result<RatesCatalog, String>> = OnceLock::new();

impl RatesCatalog {
    /// Returns the process-wide [`RatesCatalog`] ([`Self::try_builtin`]).
    ///
    /// # Panics
    /// Where [`Self::try_builtin`] fails: upstream stops the run when
    /// `rates_init` fails (`star/private/star_private_def.f90:481-491`).
    #[must_use]
    pub fn builtin() -> &'static Self {
        match Self::try_builtin() {
            Ok(cat) => cat,
            Err(e) => panic!("{e}"),
        }
    }

    /// Returns the process-wide [`RatesCatalog`], built on first use from
    /// `rates_data` under the SPYRES data directory
    /// ([`catalog_from_data_dir`]).
    ///
    /// # Errors
    /// [`RatesError::InvalidTableData`] when `rates_init` fails, for example
    /// when the `rates_data` bundle is not installed (`spyres data fetch`).
    pub fn try_builtin() -> Result<&'static Self, RatesError> {
        CATALOG
            .get_or_init(|| {
                catalog_from_data_dir(
                    &spyres_utils::resolve_spyres_data_dir(),
                    NuclideCatalog::builtin_ref(),
                )
                .map_err(|e| e.to_string())
            })
            .as_ref()
            .map_err(|e| RatesError::InvalidTableData(e.clone()))
    }

    /// Looks up a [`ReactionInfo`] by 1-based reaction ID `ir` (`1..=316`).
    ///
    /// # Errors
    /// Returns [`RatesError::UnknownReaction`] if `ir` is out of bounds.
    pub fn reaction_by_id(
        &self,
        ir: usize,
    ) -> Result<&ReactionInfo, RatesError> {
        if ir == 0 || ir > self.reactions.len() {
            return Err(RatesError::UnknownReaction(format!("id={ir}")));
        }
        Ok(&self.reactions[ir - 1])
    }

    /// Looks up a 1-based reaction ID `ir` (`1..=316`) by reaction handle name.
    #[must_use]
    pub fn reaction_id_by_name(&self, name: &str) -> Option<usize> {
        self.reaction_by_name.get(name.trim()).copied()
    }

    /// `reaclib_reverse(handle)` (`rates/public/rates_def.f90:986-993`):
    /// the `reverse_dict` index of `handle`, `0` when it is not a reverse
    /// handle.
    #[must_use]
    pub fn reaclib_reverse(&self, handle: &str) -> usize {
        self.reaclib_index
            .reverse_index
            .get(handle.trim_end())
            .copied()
            .unwrap_or(0)
    }

    /// `do_reaclib_indices_for_reaction(handle)`
    /// (`rates/private/reaclib_eval.f90:239-267`): the `lo..=hi` entries of
    /// the forward handle, `None` where upstream sets `ierr = -1`.
    #[must_use]
    pub fn reaclib_indices_for_reaction(
        &self,
        handle: &str,
    ) -> Option<(usize, usize)> {
        self.reaclib_index
            .forward_range
            .get(handle.trim_end())
            .copied()
    }

    /// `reaclib_rates% reaction_handle(i)` for the 1-based entry `i`.
    #[must_use]
    pub fn reaclib_reaction_handle(&self, i: usize) -> Option<&str> {
        self.reaclib_index
            .handle_at
            .get(i.wrapping_sub(1))
            .map(String::as_str)
    }

    /// Returns `(is_reverse, &[ReaclibTerm])` for a REACLIB reaction handle.
    ///
    /// # Errors
    /// Returns [`RatesError::UnknownReaction`] if `handle` is not found.
    pub fn reaclib_terms(
        &self,
        handle: &str,
    ) -> Result<(bool, &[ReaclibTerm]), RatesError> {
        self.reaclib_handles
            .get(handle.trim())
            .map(|(rev, v)| (*rev, v.as_slice()))
            .ok_or_else(|| RatesError::UnknownReaction(handle.to_string()))
    }

    /// Evaluates a 1D `interp_pm` rate table for 1-based reaction ID `ir` at `temp` ($\mathrm{K}$).
    ///
    /// # Errors
    /// Returns [`RatesError::UnknownReaction`] if `ir` has no tabulated rate
    /// table or [`RatesError::InvalidTableData`] if interpolation fails.
    pub fn eval_rate_table(
        &self,
        ir: usize,
        temp: f64,
    ) -> Result<(f64, f64), RatesError> {
        let (t8s, f1) = self.rate_tables.get(&ir).ok_or_else(|| {
            RatesError::UnknownReaction(format!("rate_table id={ir}"))
        })?;
        eval_interp_rate_table(t8s, f1, temp)
    }

    /// Looks up `(halflife, qneu)` from `weak_info.list` by `(lhs_id, rhs_id)`.
    #[must_use]
    pub fn weak_info_by_ids(
        &self,
        lhs_id: u16,
        rhs_id: u16,
    ) -> Option<(f64, f64)> {
        self.weak_info.get(&(lhs_id, rhs_id)).copied()
    }

    /// Looks up a [`WeakTable`] by `(lhs_name, rhs_name)`.
    ///
    /// # Errors
    /// Returns [`RatesError::UnknownWeakPair`] if the pair is not in `weak_tables`.
    pub fn weak_by_pair(
        &self,
        lhs: &str,
        rhs: &str,
    ) -> Result<&WeakTable, RatesError> {
        let key = (lhs.trim().to_string(), rhs.trim().to_string());
        let &idx = self
            .weak_pair_map
            .get(&key)
            .ok_or(RatesError::UnknownWeakPair(key.0, key.1))?;
        Ok(&self.weak_tables[idx])
    }

    /// Looks up a [`SuzukiTable`] by `(lhs_name, rhs_name)`.
    #[must_use]
    pub fn suzuki_by_pair(&self, lhs: &str, rhs: &str) -> Option<&SuzukiTable> {
        self.suzuki_pair_map
            .get(&(lhs.trim().to_string(), rhs.trim().to_string()))
    }

    /// Returns `true` when `(lhs_id, rhs_id)` is populated solely by the
    /// default `weak_rate_list.txt` overlay (entries past the base
    /// `weakreactions.tables` catalog, `rates/private/load_weak.f90:491-503`,
    /// `#897`), rather than the base `weakreactions.tables` catalog itself.
    #[must_use]
    pub fn is_default_weak_list_only_pair(
        &self,
        lhs_id: u16,
        rhs_id: u16,
    ) -> bool {
        let base_slice = self
            .weak_tables
            .get(..crate::user_tables::DEFAULT_WEAKLIB_BASE_COUNT)
            .unwrap_or(&self.weak_tables);
        let in_base = base_slice
            .iter()
            .any(|t| t.lhs_id == lhs_id && t.rhs_id == rhs_id);
        let in_overlay = self
            .weak_tables
            .get(crate::user_tables::DEFAULT_WEAKLIB_BASE_COUNT..)
            .is_some_and(|extra| {
                extra
                    .iter()
                    .any(|t| t.lhs_id == lhs_id && t.rhs_id == rhs_id)
            });
        in_overlay && !in_base
    }

    /// Returns `(states_lhs, states_rhs, transitions, z_lhs, z_rhs, q_tot)` for
    /// special `ecapture` transitions (`aic.states` / `aic.transitions`, which
    /// embeds both `wd_aic` and `test_special` level schemes).
    ///
    /// # Errors
    /// Returns [`RatesError::UnknownWeakPair`] if `(lhs, rhs)` is absent from
    /// the ecapture tables, or [`RatesError::InvalidTableData`] if either
    /// isotope is missing from [`NuclideCatalog`].
    pub fn special_ecapture_data(
        &self,
        lhs: &str,
        rhs: &str,
    ) -> Result<
        (
            &[(f64, f64)],
            &[(f64, f64)],
            &[(isize, isize, f64)],
            f64,
            f64,
            f64,
        ),
        RatesError,
    > {
        let _ = self;
        EcaptureTables::builtin().pair_data(lhs, rhs)
    }
}
