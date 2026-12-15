// SPDX-License-Identifier: GPL-3.0-or-later
//! Network initialization, reaction-kind ordering, and [`NetGeneralInfo`]
//! construction (`net/private/net_initialize.f90`).

use std::collections::HashMap;
use std::sync::Arc;

use spyres_chem::NuclideCatalog;
use spyres_const::MEV2GR;
use spyres_rates::{RateTable1D, RatesCatalog, ReactionInfo, WeakTable};

use crate::approx21::Approx21Indices;
use crate::parser::ParsedNetDef;
use crate::rate_cache::{
    build_rate_tables_in_run_with_policy, compute_net_identity_id,
};
use crate::reaction_synth::mesa_reaction_qtotal;
use crate::reverse_pairs::HARDWIRED_REVERSE_PAIRS;
use crate::run_state::RatesRun;
use crate::screen::try_init_screening_tables;
use crate::types::{
    NetError, NetGeneralInfo, ReaclibKind, ReactionKind, ScreenPairParams,
    MAX_SAFE_LOGT_FOR_RATES, RATTAB_TLO,
};

pub use crate::rate_cache::{global_logttab, global_ttab};

/// Returns `true` when `rxn` is any weak reaction matching upstream
/// `is_weak_reaction` (`rates/public/rates_lib.f90:428-434`).
#[must_use]
pub(crate) fn is_weak_reaction(rxn: &ReactionInfo) -> bool {
    (rxn.weak_isos[0] > 0 && rxn.weak_isos[1] > 0) || rxn.std_qneu > 0.0
}

/// `set_reaction_kinds` (`net/private/net_initialize.f90:1413-1647`):
/// `rev_id(rxn)` is `reverse_reaction_id(ir)` (`0` for none) and
/// `in_net(id)` whether reaction `id` is in this net.
fn classify_reaclib_kinds(
    reactions: &[ReactionInfo],
    rev_id: &dyn Fn(&ReactionInfo) -> usize,
    in_net: &dyn Fn(usize) -> bool,
) -> Result<(Vec<ReaclibKind>, Vec<usize>), NetError> {
    let nuclides = NuclideCatalog::builtin_ref();
    let req_u16 = |name: &str| {
        nuclides
            .get_nuclide_index(name)
            .map(|id| id as u16)
            .ok_or_else(|| NetError::InvalidReactionOrIso(name.to_string()))
    };
    let ineut = req_u16("neut")?;
    let ih1 = req_u16("h1")?;
    let ihe4 = req_u16("he4")?;

    let n = reactions.len();
    let mut kinds = vec![ReaclibKind::Other; n];
    let mut rev_ids = vec![0_usize; n];

    for (i, rxn) in reactions.iter().enumerate() {
        let ir = rxn.id;
        if is_weak_reaction(rxn) || !rxn.name.starts_with("r_") {
            continue;
        }
        // `net_initialize.f90:1454-1462`: `reverse_id(i)` is set before the
        // check that the reverse is in this net.
        let r_ir = rev_id(rxn);
        if r_ir == 0 {
            continue;
        }
        rev_ids[i] = r_ir;
        if !in_net(r_ir) {
            continue;
        }
        if rxn.num_in > 2 || rxn.num_out > 2 {
            continue;
        }
        let num_in1 = rxn.in_num[0];
        let iso_in1 = rxn.in_iso[0];
        let num_in2 = rxn.in_num[1];
        let iso_in2 = rxn.in_iso[1];
        let num_out1 = rxn.out_num[0];
        let iso_out1 = rxn.out_iso[0];
        let num_out2 = rxn.out_num[1];
        let iso_out2 = rxn.out_iso[1];

        if iso_in1 == 0 || iso_out1 == 0 || num_in1 > 3 || num_out1 > 3 {
            continue;
        }
        if iso_in2 == 0 {
            if iso_out2 > 0 || (num_in1 == 1 && num_out1 == 1) {
                continue;
            }
            kinds[i] = if r_ir < ir {
                ReaclibKind::Other
            } else {
                ReaclibKind::GeneralOneOne
            };
            continue;
        }
        if iso_out2 == 0 {
            if num_in1 > 1 || num_in2 > 1 || num_out1 > 1 {
                kinds[i] = ReaclibKind::GeneralTwoOne;
                continue;
            }
        } else if num_in1 > 1 || num_in2 > 1 || num_out1 > 1 || num_out2 > 1 {
            kinds[i] = if r_ir == 0 {
                ReaclibKind::Other
            } else {
                ReaclibKind::GeneralTwoTwo
            };
            continue;
        }

        let z_in1 = nuclides.get_by_id(usize::from(iso_in1)).map_or(0, |e| e.z);
        let z_in2 = nuclides.get_by_id(usize::from(iso_in2)).map_or(0, |e| e.z);
        let in_a = if z_in1 <= z_in2 { iso_in1 } else { iso_in2 };

        if iso_out2 == 0 {
            kinds[i] = if in_a == ineut {
                ReaclibKind::Ng
            } else if in_a == ihe4 {
                ReaclibKind::Ag
            } else if in_a == ih1 {
                ReaclibKind::Pg
            } else {
                ReaclibKind::GeneralTwoOne
            };
        } else {
            let z_o1 =
                nuclides.get_by_id(usize::from(iso_out1)).map_or(0, |e| e.z);
            let z_o2 =
                nuclides.get_by_id(usize::from(iso_out2)).map_or(0, |e| e.z);
            let out_c = if z_o1 <= z_o2 { iso_out1 } else { iso_out2 };
            if in_a == ihe4 {
                kinds[i] = if out_c == ih1 {
                    ReaclibKind::Ap
                } else if out_c == ineut {
                    ReaclibKind::An
                } else {
                    ReaclibKind::GeneralTwoTwo
                };
            } else if in_a == ih1 {
                if out_c == ineut {
                    kinds[i] = ReaclibKind::Pn;
                } else if out_c == ihe4 {
                    kinds[i] = ReaclibKind::Other;
                    continue;
                } else {
                    kinds[i] = ReaclibKind::GeneralTwoTwo;
                }
            } else if in_a == ineut {
                if out_c == ih1 || out_c == ihe4 {
                    kinds[i] = ReaclibKind::Other;
                    continue;
                }
                kinds[i] = ReaclibKind::GeneralTwoTwo;
            } else {
                kinds[i] = ReaclibKind::GeneralTwoTwo;
            }
            if kinds[i] == ReaclibKind::GeneralTwoTwo && r_ir > ir {
                kinds[i] = ReaclibKind::Other;
            }
        }
    }
    Ok((kinds, rev_ids))
}

impl NetGeneralInfo {
    /// Compiles and initializes a complete [`NetGeneralInfo`] from an embedded
    /// `.net` file name (e.g., `"basic.net"`, `"approx21.net"`).
    ///
    /// # Errors
    /// Returns [`NetError`] if the file is unknown or fails to initialize.
    pub fn from_name(net_filename: &str) -> Result<Self, NetError> {
        let parsed = ParsedNetDef::parse_from_name(net_filename)?;
        Self::from_parsed(parsed)
    }

    /// Compiles and initializes a [`NetGeneralInfo`] from an embedded `.net`
    /// file name or a case-local file in `search_dir`.
    ///
    /// # Errors
    /// Returns [`NetError`] if the file is unknown or fails to initialize.
    pub fn from_name_or_dir(
        net_filename: &str,
        search_dir: Option<&std::path::Path>,
    ) -> Result<Self, NetError> {
        Self::from_name_or_dir_with_rate_overrides(
            net_filename,
            search_dir,
            &[],
        )
    }

    /// Compiles and initializes a [`NetGeneralInfo`] from an embedded `.net`
    /// file name or a case-local file in `search_dir`, overriding raw rate
    /// tables for the specified `(reaction_name, table)` entries
    /// (`read_rates_from_files` in `star/private/net.f90:735`).
    ///
    /// # Errors
    /// Returns [`NetError`] if the `.net` file cannot be parsed, an override
    /// reaction name is unrecognized, or rate-table spline construction fails.
    pub fn from_name_or_dir_with_rate_overrides(
        net_filename: &str,
        search_dir: Option<&std::path::Path>,
        rate_overrides: &[(String, Arc<RateTable1D>)],
    ) -> Result<Self, NetError> {
        Self::from_name_or_dir_in_run(
            net_filename,
            search_dir,
            rate_overrides,
            &RatesRun::uncached(),
        )
    }

    /// As [`Self::from_name_or_dir_with_rate_overrides`], defining the net
    /// in `run` ([`Self::from_parsed_in_run`], #1656).
    ///
    /// # Errors
    /// As [`Self::from_parsed_in_run`].
    pub fn from_name_or_dir_in_run(
        net_filename: &str,
        search_dir: Option<&std::path::Path>,
        rate_overrides: &[(String, Arc<RateTable1D>)],
        run: &RatesRun,
    ) -> Result<Self, NetError> {
        Self::from_name_or_dir_in_run_with_policy(
            net_filename,
            search_dir,
            rate_overrides,
            true,
            run,
        )
    }

    /// As [`Self::from_name_or_dir_in_run`], letting callers mirror a local
    /// `rate_list.txt` that replaces default `op_code == 1` tables
    /// (`use_default_rate_tables = false`, `#896`).
    ///
    /// # Errors
    /// As [`Self::from_parsed_in_run`].
    pub fn from_name_or_dir_in_run_with_policy(
        net_filename: &str,
        search_dir: Option<&std::path::Path>,
        rate_overrides: &[(String, Arc<RateTable1D>)],
        use_default_rate_tables: bool,
        run: &RatesRun,
    ) -> Result<Self, NetError> {
        let parsed =
            ParsedNetDef::parse_from_name_or_dir(net_filename, search_dir)?;
        Self::from_parsed_in_run_with_policy(
            parsed,
            rate_overrides,
            use_default_rate_tables,
            run,
        )
    }

    /// Installs user weak tables (`weak_rate_list.txt`,
    /// `rates/private/load_weak.f90:467-707`), keyed by their `(lhs, rhs)`
    /// `chem_id` pair. Upstream replaces the process-wide table of the pair
    /// (`load_weak.f90:618`), so every weak evaluation of that pair reads it:
    /// the network's weak reactions (`net_eval.f90:704-716`) and the
    /// `approx21` `ni56`/`co56` captures (`net_derivs.f90:1582-1667`).
    pub fn set_user_weak_tables(&mut self, tables: &[Arc<WeakTable>]) {
        self.user_weak_tables = tables
            .iter()
            .map(|t| ((t.lhs_id, t.rhs_id), Arc::clone(t)))
            .collect();
    }

    /// Installs tables from a case-local `weak_rate_list.txt` (`#897`):
    /// activates local pairs in `weaklib_ids` and clears `weaklib_ids` for
    /// pairs that originate solely in the default `weak_rate_list.txt`
    /// (`be7 -> li7`) when omitted from the local list
    /// (`rates/private/load_weak.f90:491-503`).
    pub fn set_local_weak_tables(&mut self, tables: &[Arc<WeakTable>]) {
        self.set_user_weak_tables(tables);
        let nuclides = NuclideCatalog::builtin_ref();
        let cat = RatesCatalog::builtin();
        let next_custom_id = cat.weak_tables.len().max(1) + 1;
        for (k, &rxn_num) in self.weak_reaction_num.iter().enumerate() {
            let rxn = &self.reactions[rxn_num - 1];
            let pair = (rxn.weak_isos[0], rxn.weak_isos[1]);
            if self.user_weak_tables.contains_key(&pair) {
                if self.weaklib_ids[k] == 0 {
                    self.weaklib_ids[k] = next_custom_id + k;
                }
                continue;
            }
            let lhs = nuclides
                .get_by_id(usize::from(pair.0))
                .map_or("", |e| e.name.as_str());
            let rhs = nuclides
                .get_by_id(usize::from(pair.1))
                .map_or("", |e| e.name.as_str());
            if lhs == "be7" && rhs == "li7" {
                self.weaklib_ids[k] = 0;
            }
        }
    }

    /// The user weak table installed for the `(lhs, rhs)` `chem_id` pair
    /// `weak_isos`, if any (see [`Self::set_user_weak_tables`]).
    #[must_use]
    pub fn user_weak_table(&self, weak_isos: [u16; 2]) -> Option<&WeakTable> {
        if self.user_weak_tables.is_empty() {
            return None;
        }
        self.user_weak_tables
            .get(&(weak_isos[0], weak_isos[1]))
            .map(AsRef::as_ref)
    }

    /// Compiles and initializes a [`NetGeneralInfo`] from a [`ParsedNetDef`].
    pub fn from_parsed(parsed: ParsedNetDef) -> Result<Self, NetError> {
        Self::from_parsed_with_rate_overrides(parsed, &[])
    }

    /// Compiles and initializes a [`NetGeneralInfo`] from a [`ParsedNetDef`]
    /// with optional per-reaction 1D rate table overrides.
    ///
    /// Overridden reactions and their reverse detailed-balance partners bypass
    /// the process-wide `RATTAB_CACHE` so global defaults are never mutated.
    pub fn from_parsed_with_rate_overrides(
        parsed: ParsedNetDef,
        rate_overrides: &[(String, Arc<RateTable1D>)],
    ) -> Result<Self, NetError> {
        Self::from_parsed_in_run(parsed, rate_overrides, &RatesRun::uncached())
    }

    /// Defines a net in `run` (`net_start_def` to `net_setup_tables`,
    /// `net/public/net_lib.f90`): its reverse-reaction writes, `check_pair`,
    /// reaction order and kinds, `approx21` positions and rate tables all
    /// read and write the run's state (#1656).
    ///
    /// # Errors
    /// As [`Self::from_parsed_with_rate_overrides`], and where a rate table
    /// the run creates fails as upstream does.
    pub fn from_parsed_in_run(
        parsed: ParsedNetDef,
        rate_overrides: &[(String, Arc<RateTable1D>)],
        run: &RatesRun,
    ) -> Result<Self, NetError> {
        Self::from_parsed_in_run_with_policy(
            parsed,
            rate_overrides,
            true,
            run,
        )
    }

    /// As [`Self::from_parsed_in_run`], controlling whether built-in default
    /// `op_code == 1` tables are active when no override is supplied (`#896`).
    ///
    /// # Errors
    /// As [`Self::from_parsed_in_run`].
    pub fn from_parsed_in_run_with_policy(
        mut parsed: ParsedNetDef,
        rate_overrides: &[(String, Arc<RateTable1D>)],
        use_default_rate_tables: bool,
        run: &RatesRun,
    ) -> Result<Self, NetError> {
        let mut run_state = run.lock()?;
        let st = &mut *run_state;
        st.begin_definition();
        // Reactions beyond `reactions.list` take the next id of the run the
        // first time a net adds them (`rates_initialize.f90:1143-1160`).
        let n_builtin = RatesCatalog::builtin().reactions.len();
        let mut dynamic: Vec<&mut ReactionInfo> = parsed
            .active_reactions
            .values_mut()
            .filter(|r| r.id > n_builtin)
            .collect();
        dynamic.sort_by_key(|r| r.id);
        for r in dynamic {
            r.id = st.dynamic_reaction_id(&r.name);
        }
        for (ir, r_ir) in &parsed.reverse_writes {
            st.set_reverse(ir, r_ir.as_deref());
        }
        // `check_for_hardwired_pairs` (`net_initialize.f90:1358-1390, 1972`).
        for &(s1, s2) in HARDWIRED_REVERSE_PAIRS {
            st.check_pair(s1, s2);
        }
        let nuclides = NuclideCatalog::builtin_ref();
        let mut chem_id: Vec<usize> = parsed.active_isos.into_iter().collect();
        chem_id.sort_unstable();
        let num_isos = chem_id.len();
        if num_isos == 0 {
            return Err(NetError::ParseError(
                "setup_iso_info: net must contain at least one isotope"
                    .to_string(),
            ));
        }
        let max_cid = nuclides
            .len()
            .max(chem_id.iter().copied().max().unwrap_or(0));
        let mut net_iso = vec![0_usize; max_cid + 1];
        for (idx, &cid) in chem_id.iter().enumerate() {
            if cid == 0 || nuclides.get_by_id(cid).is_none() {
                return Err(NetError::InvalidReactionOrIso(format!(
                    "setup_iso_info: invalid chem_id {cid} (#169)"
                )));
            }
            net_iso[cid] = idx + 1;
        }

        let mut rxn_map: HashMap<usize, ReactionInfo> = parsed
            .active_reactions
            .into_values()
            .map(|mut r| {
                if let Some(q) = mesa_reaction_qtotal(nuclides, &r) {
                    r.std_q = q;
                }
                (r.id, r)
            })
            .collect();
        let mut reactions: Vec<ReactionInfo> =
            rxn_map.values().cloned().collect();
        reactions.sort_by(|a, b| a.name.cmp(&b.name));

        let num_reactions = reactions.len();
        let in_net_ids: std::collections::HashSet<usize> =
            reactions.iter().map(|r| r.id).collect();
        let (mut reaction_reaclib_kind, mut reverse_id_for_kind_ne_other) =
            classify_reaclib_kinds(
                &reactions,
                &|r: &ReactionInfo| {
                    st.reverse_of(&r.name).map_or(0, |p| st.reaction_id(p))
                },
                &|id| in_net_ids.contains(&id),
            )?;
        let mut reaction_id: Vec<usize> =
            reactions.iter().map(|r| r.id).collect();
        let mut rtab: HashMap<usize, usize> = reaction_id
            .iter()
            .enumerate()
            .map(|(i, &ir)| (ir, i + 1))
            .collect();

        // Group by kind = 1..=9 (`other_kind = 0` goes last)
        let mut i = 0_usize;
        'kind_loop: for kind_code in 1..=9_u8 {
            while i < num_reactions
                && (reaction_reaclib_kind[i] as u8) == kind_code
            {
                i += 1;
                if i >= num_reactions {
                    break 'kind_loop;
                }
            }
            loop {
                let mut found_one = false;
                for j in (i + 1)..num_reactions {
                    if (reaction_reaclib_kind[j] as u8) != kind_code {
                        continue;
                    }
                    reaction_reaclib_kind.swap(i, j);
                    reverse_id_for_kind_ne_other.swap(i, j);
                    reaction_id.swap(i, j);
                    rtab.insert(reaction_id[i], i + 1);
                    rtab.insert(reaction_id[j], j + 1);
                    found_one = true;
                    break;
                }
                if !found_one {
                    break;
                }
                i += 1;
                if i >= num_reactions {
                    break 'kind_loop;
                }
            }
        }

        // Reorder so forward + reverse pairs are adjacent
        let mut idx = 0_usize;
        while idx + 1 < num_reactions {
            if reaction_reaclib_kind[idx] == ReaclibKind::Other {
                idx += 1;
                continue;
            }
            let r_ir = reverse_id_for_kind_ne_other[idx];
            if r_ir == 0 {
                return Err(NetError::InvalidReactionOrIso(format!(
                    "setup_reaction_info: missing reverse id for '{}' \
                     (net_initialize.f90:2050-2054)",
                    reactions[idx].name
                )));
            }
            let Some(&r_i_1based) = rtab.get(&r_ir) else {
                idx += 1;
                continue;
            };
            let r_idx = r_i_1based - 1;
            if r_idx <= idx {
                return Err(NetError::InvalidReactionOrIso(format!(
                    "setup_reaction_info: reverse pair index {r_idx} <= {idx} (net_initialize.f90:2061-2069)"
                )));
            }
            let ir = reaction_id[idx];
            idx += 1;
            for k in (idx..r_idx).rev() {
                reaction_reaclib_kind[k + 1] = reaction_reaclib_kind[k];
                reverse_id_for_kind_ne_other[k + 1] =
                    reverse_id_for_kind_ne_other[k];
                reaction_id[k + 1] = reaction_id[k];
                rtab.insert(reaction_id[k + 1], k + 2);
            }
            reaction_reaclib_kind[idx] = ReaclibKind::Other;
            reverse_id_for_kind_ne_other[idx] = ir;
            reaction_id[idx] = r_ir;
            rtab.insert(r_ir, idx + 1);
            idx += 1;
        }

        let ordered_reactions: Vec<ReactionInfo> = reaction_id
            .iter()
            .map(|id| {
                rxn_map.remove(id).ok_or_else(|| {
                    NetError::InvalidReactionOrIso(format!(
                        "setup_reaction_info: missing reaction id {id}"
                    ))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;

        let ineut = nuclides.get_nuclide_index("neut").unwrap_or(1) as u16;
        let iprot = nuclides.get_nuclide_index("prot").unwrap_or(3) as u16;
        let ih1 = nuclides.get_nuclide_index("h1").unwrap_or(2) as u16;
        let rates_cat = RatesCatalog::builtin();

        let mut reaction_kind = Vec::with_capacity(num_reactions);
        let mut weak_reaction_index = vec![0_usize; num_reactions];
        let mut weak_reaction_num = Vec::new();
        let mut weaklib_ids = Vec::new();
        let mut reaction_max_z = Vec::with_capacity(num_reactions);
        let mut reaction_max_z_plus_n = Vec::with_capacity(num_reactions);

        for (k, rxn) in ordered_reactions.iter().enumerate() {
            let mut max_z = 0_i32;
            let mut max_a = 0_i32;
            for &cid in rxn
                .in_iso
                .iter()
                .take(rxn.num_in)
                .chain(rxn.out_iso.iter().take(rxn.num_out))
            {
                if cid > 0 {
                    if let Some(e) = nuclides.get_by_id(usize::from(cid)) {
                        let ez = e.z as i32;
                        let ea = e.z_plus_n as i32;
                        if ez > max_z || (ez == max_z && ea > max_a) {
                            max_z = ez;
                            max_a = ea;
                        }
                    }
                }
            }
            reaction_max_z.push(max_z);
            reaction_max_z_plus_n.push(max_a);

            if is_weak_reaction(rxn) {
                reaction_kind.push(ReactionKind::Weak);
                weak_reaction_num.push(k + 1);
                weak_reaction_index[k] = weak_reaction_num.len();
                let lhs = nuclides
                    .get_by_id(usize::from(rxn.weak_isos[0]))
                    .map_or("", |e| e.name.as_str());
                let rhs = nuclides
                    .get_by_id(usize::from(rxn.weak_isos[1]))
                    .map_or("", |e| e.name.as_str());
                let w_id = rates_cat.weak_by_pair(lhs, rhs).map_or(0, |w| w.id);
                weaklib_ids.push(w_id);
            } else {
                let mut has_neut = false;
                let mut has_prot = false;
                for &cid in rxn
                    .in_iso
                    .iter()
                    .take(rxn.num_in)
                    .chain(rxn.out_iso.iter().take(rxn.num_out))
                {
                    if cid == ineut {
                        has_neut = true;
                    }
                    if cid == iprot || cid == ih1 {
                        has_prot = true;
                    }
                }
                if has_neut && !has_prot {
                    reaction_kind.push(ReactionKind::Neut);
                } else if has_prot {
                    reaction_kind.push(ReactionKind::Prot);
                } else {
                    reaction_kind.push(ReactionKind::OtherStrong);
                }
            }
        }

        let mut z158 = Vec::with_capacity(num_isos);
        let mut z52 = Vec::with_capacity(num_isos);
        let mut mion = Vec::with_capacity(num_isos);
        for &cid in &chem_id {
            let e = nuclides.get_by_id(cid).ok_or_else(|| {
                NetError::InvalidReactionOrIso(format!(
                    "setup_iso_info: unknown chem_id {cid}"
                ))
            })?;
            let zf = e.z as f64;
            z158.push(spyres_math::pow(zf, 1.58));
            z52.push(spyres_math::pow(zf, 2.50));
            mion.push(
                nuclides.get_mass_excess(cid).map_err(|e| {
                    NetError::InvalidReactionOrIso(e.to_string())
                })? * MEV2GR,
            );
        }

        let net_reaction_by_name = ordered_reactions
            .iter()
            .enumerate()
            .map(|(i, r)| (r.name.clone(), i + 1))
            .collect();
        let net_reaction_by_id = ordered_reactions
            .iter()
            .enumerate()
            .map(|(i, r)| (r.id, i + 1))
            .collect();

        let rattab_splines = build_rate_tables_in_run_with_policy(
            &ordered_reactions,
            st,
            rate_overrides,
            use_default_rate_tables,
        )?;
        let identity_id = compute_net_identity_id(
            &parsed.net_filename,
            &chem_id,
            &ordered_reactions,
            parsed.doing_approx21,
            parsed.add_co56_to_approx21,
            parsed.approx21_ye_iso,
            parsed.fe56ec_n_neut,
            rate_overrides,
        );

        let mut info = Self {
            net_filename: parsed.net_filename,
            identity_id,
            num_isos,
            num_reactions,
            num_wk_reactions: weak_reaction_num.len(),
            chem_id,
            net_iso,
            reactions: ordered_reactions,
            net_reaction_by_name,
            net_reaction_by_id,
            reaction_reaclib_kind,
            reaction_kind,
            reverse_id_for_kind_ne_other,
            weak_reaction_index,
            weak_reaction_num,
            weaklib_ids,
            reaction_max_z,
            reaction_max_z_plus_n,
            z158,
            z52,
            mion,
            screen_params: vec![ScreenPairParams::default(); num_reactions],
            rattab_splines,
            log_tcut_lo: RATTAB_TLO,
            log_tcut_lim: RATTAB_TLO + 0.1,
            doing_approx21: parsed.doing_approx21,
            add_co56_to_approx21: parsed.add_co56_to_approx21,
            approx21_ye_iso: parsed.approx21_ye_iso,
            fe56ec_n_neut: parsed.fe56ec_n_neut,
            fe56ec_fake_factor: 1.0e-4,
            min_t_for_fe56ec_fake_factor: 3.0e9,
            reaction_neuqs_factor: 1.0,
            use_3a_fl87: false,
            use_suzuki_weak_rates: false,
            special_weak_rates: None,
            max_safe_logt_for_rates: MAX_SAFE_LOGT_FOR_RATES,
            user_weak_tables: HashMap::new(),
            approx21_positions: run.approx21(),
        };
        drop(run_state);
        if info.doing_approx21 {
            // `set_approx21` (`net/private/net_approx21.f90:2716-2735`) sets
            // module globals: the last `approx21` net defined wins.
            let idx = Approx21Indices::try_from_net(&info)?;
            *info.approx21_positions.write().map_err(|e| {
                NetError::IntegrationError(format!(
                    "approx21 positions poisoned: {e}"
                ))
            })? = Some(idx);
        }
        try_init_screening_tables(&mut info)?;
        Ok(info)
    }
}
