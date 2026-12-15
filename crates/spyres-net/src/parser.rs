// SPDX-License-Identifier: GPL-3.0-or-later
//! Recursive `.net` parser resolving embedded bundles, disk files, isotopes,
//! and nuclear reactions (`net/private/net_initialize.f90`).

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use spyres_chem::{chem_get_element_id, NuclideCatalog};
use spyres_rates::ReactionInfo;

use crate::net_bundle::SPECIAL_CASE_REACTIONS;
use crate::net_tokens::{list_directed_usize, tokenize_net, NetToken};
use crate::reaction_synth::synthesize_reaction_info;
use crate::types::NetError;

pub use crate::net_bundle::builtin_net_files;

/// Intermediate builder state populated while parsing `.net` files.
#[derive(Debug, Clone)]
pub struct ParsedNetDef {
    /// Primary `.net` filename.
    pub net_filename: String,
    /// Set of active 1-based `chem_id` values.
    pub active_isos: HashSet<usize>,
    /// Active reactions keyed by reaction handle name.
    pub active_reactions: HashMap<String, ReactionInfo>,
    /// The writes `reverse_reaction_id(ir) = r_ir` reading the net file
    /// makes, in order (`net/private/net_initialize.f90:785-951`); `None` is
    /// `r_ir = 0`.
    pub reverse_writes: Vec<(String, Option<String>)>,
    /// Whether `approx21` or `approx21_plus_co56` was requested.
    pub doing_approx21: bool,
    /// Whether `co56` is included in `approx21`.
    pub add_co56_to_approx21: bool,
    /// 1-based `chem_id` of the `approx21` neutron-rich sink isotope.
    pub approx21_ye_iso: usize,
    /// Neutron count offset `fe56ec_n_neut` for `approx21`.
    pub fe56ec_n_neut: i32,
    next_dynamic_id: usize,
}

/// Id given to the first reaction a net adds beyond `reactions.list`:
/// `increase_num_reactions` appends after `rates_reaction_id_max`
/// (`rates/private/rates_initialize.f90:1143`).
fn first_dynamic_reaction_id() -> usize {
    spyres_rates::RatesCatalog::builtin().reactions.len() + 1
}

impl ParsedNetDef {
    /// Parses a named `.net` file from the embedded bundle.
    pub fn parse_from_name(net_filename: &str) -> Result<Self, NetError> {
        Self::parse_from_name_or_dir(net_filename, None)
    }

    /// Parses a named `.net` file from the embedded bundle or an optional
    /// case-local directory `search_dir`.
    pub fn parse_from_name_or_dir(
        net_filename: &str,
        search_dir: Option<&Path>,
    ) -> Result<Self, NetError> {
        let mut def = Self {
            net_filename: net_filename.trim().to_string(),
            active_isos: HashSet::new(),
            active_reactions: HashMap::new(),
            reverse_writes: Vec::new(),
            doing_approx21: false,
            add_co56_to_approx21: false,
            approx21_ye_iso: 0,
            fe56ec_n_neut: 0,
            next_dynamic_id: first_dynamic_reaction_id(),
        };
        def.read_net_file(net_filename.trim(), search_dir)?;
        if def.doing_approx21 {
            def.mark_approx21()?;
        }
        Ok(def)
    }

    fn read_net_file(
        &mut self,
        filename: &str,
        search_dir: Option<&Path>,
    ) -> Result<(), NetError> {
        self.read_net_file_with_depth(filename, search_dir, 0)
    }

    fn validate_al26_isomers(&self) -> Result<(), NetError> {
        let nuclides = NuclideCatalog::builtin_ref();
        let req_iso = |name: &str| {
            nuclides
                .get_nuclide_index(name)
                .ok_or_else(|| NetError::InvalidReactionOrIso(name.to_string()))
        };
        let has_al26 = self.active_isos.contains(&req_iso("al26")?);
        let has_al26_1 = self.active_isos.contains(&req_iso("al26-1")?);
        let has_al26_2 = self.active_isos.contains(&req_iso("al26-2")?);
        if has_al26 && (has_al26_1 || has_al26_2) {
            return Err(NetError::ParseError(
                "cannot specify al26 and al26-1 or al26-2".to_string(),
            ));
        }
        if has_al26_1 && !has_al26_2 {
            return Err(NetError::ParseError(
                "must specify al26-2 if al26-1 is set".to_string(),
            ));
        }
        if has_al26_2 && !has_al26_1 {
            return Err(NetError::ParseError(
                "must specify al26-1 if al26-2 is set".to_string(),
            ));
        }
        Ok(())
    }

    fn read_net_file_with_depth(
        &mut self,
        filename: &str,
        search_dir: Option<&Path>,
        depth: usize,
    ) -> Result<(), NetError> {
        // `#1856` cyclic-include stack-overflow guard (unreachable on valid MESA
        // nets, which are finite acyclic includes).
        const MAX_NET_INCLUDE_DEPTH: usize = 32;
        let trimmed = filename.trim();
        if trimmed.is_empty() {
            return Err(NetError::UnknownNetFile(filename.to_string()));
        }
        if depth > MAX_NET_INCLUDE_DEPTH {
            return Err(NetError::ParseError(format!(
                "net include depth exceeded {MAX_NET_INCLUDE_DEPTH} while reading '{trimmed}' (#1856)"
            )));
        }
        // Upstream MESA `net/private/net_initialize.f90:286-302`
        // (`do_read_net_file`): resolve `<dir>/<file>`, then
        // `<dir>/nets/<file>`, then built-in `data/net_data/nets/<file>`.
        let (local_path, nets_sub_path) = match search_dir {
            Some(dir) => (dir.join(trimmed), dir.join("nets").join(trimmed)),
            None => (
                Path::new(trimmed).to_path_buf(),
                Path::new("nets").join(trimmed),
            ),
        };
        let files = builtin_net_files();
        let mut owned_src = None;
        for candidate in [&local_path, &nets_sub_path] {
            if candidate.is_file() {
                owned_src =
                    Some(fs::read_to_string(candidate).map_err(|e| {
                        NetError::ParseError(format!(
                            "failed to read net file '{trimmed}': {e}"
                        ))
                    })?);
                break;
            }
        }
        let src: &str = if let Some(ref s) = owned_src {
            s.as_str()
        } else if let Some(s) = files.get(trimmed) {
            s.as_str()
        } else {
            return Err(NetError::UnknownNetFile(trimmed.to_string()));
        };
        let tokens = tokenize_net(src);
        let mut idx = 0_usize;
        while idx < tokens.len() {
            let NetToken::Name(cmd) = &tokens[idx] else {
                return Err(NetError::ParseError(format!(
                    "unexpected token in {filename} at index {idx}"
                )));
            };
            idx += 1;
            match cmd.as_str() {
                "add_iso" | "add_isos" => {
                    self.do_isos(&tokens, &mut idx, true, false)?;
                }
                "remove_iso" | "remove_isos" => {
                    self.do_isos(&tokens, &mut idx, false, false)?;
                }
                "add_reaction" | "add_reactions" => {
                    self.do_reactions(&tokens, &mut idx, true)?;
                }
                "remove_reaction" | "remove_reactions" => {
                    self.do_reactions(&tokens, &mut idx, false)?;
                }
                "add_iso_and_reactions" | "add_isos_and_reactions" => {
                    self.do_isos(&tokens, &mut idx, true, true)?;
                }
                "approx21" => self.do_approx21(&tokens, &mut idx, false)?,
                "approx21_plus_co56" => {
                    self.do_approx21(&tokens, &mut idx, true)?;
                }
                "include" => {
                    let Some(NetToken::Quoted(inc)) = tokens.get(idx) else {
                        return Err(NetError::ParseError(
                            "expected quoted filename after include"
                                .to_string(),
                        ));
                    };
                    let inc_name = inc.trim().to_string();
                    idx += 1;
                    self.read_net_file_with_depth(
                        &inc_name,
                        search_dir,
                        depth + 1,
                    )?;
                }
                other => {
                    return Err(NetError::ParseError(format!(
                        "unknown net command '{other}' in {filename}"
                    )))
                }
            }
        }
        // Upstream `net_initialize.f90:394-416` runs the al26 consistency checks
        // at the end of every recursive `do_read_net_file` call (incl. includes).
        self.validate_al26_isomers()
    }

    fn do_isos(
        &mut self,
        tokens: &[NetToken],
        idx: &mut usize,
        add_flag: bool,
        add_rxns: bool,
    ) -> Result<(), NetError> {
        if tokens.get(*idx) != Some(&NetToken::LParen) {
            return Err(NetError::ParseError("expected '('".to_string()));
        }
        *idx += 1;
        let nuclides = NuclideCatalog::builtin_ref();
        while *idx < tokens.len() {
            if tokens[*idx] == NetToken::RParen {
                *idx += 1;
                return Ok(());
            }
            if tokens[*idx] == NetToken::Comma {
                *idx += 1;
                continue;
            }
            let NetToken::Name(name) = &tokens[*idx] else {
                return Err(NetError::ParseError(
                    "expected isotope or element name".to_string(),
                ));
            };
            *idx += 1;
            if let Some(cid) = nuclides.get_nuclide_index(name) {
                self.apply_iso(cid, add_flag);
                if add_rxns {
                    self.do_basic_reactions_for_iso(cid)?;
                }
            } else {
                let z = chem_get_element_id(name)
                    .or_else(|| list_directed_usize(name))
                    .ok_or_else(|| {
                        NetError::InvalidReactionOrIso(name.clone())
                    })?;
                let Some(NetToken::Name(a1_s)) = tokens.get(*idx) else {
                    return Err(NetError::ParseError(
                        "expected A1".to_string(),
                    ));
                };
                *idx += 1;
                let Some(NetToken::Name(a2_s)) = tokens.get(*idx) else {
                    return Err(NetError::ParseError(
                        "expected A2".to_string(),
                    ));
                };
                *idx += 1;
                let a1: usize = list_directed_usize(a1_s)
                    .ok_or_else(|| NetError::ParseError(a1_s.clone()))?;
                let a2: usize = list_directed_usize(a2_s)
                    .ok_or_else(|| NetError::ParseError(a2_s.clone()))?;
                for a in a1..=a2 {
                    let cid = nuclides
                        .lookup_zn_isomeric_state(z, a - z, 0)
                        .ok_or_else(|| {
                            NetError::InvalidReactionOrIso(format!(
                                "Z={z}, A={a}"
                            ))
                        })?;
                    // Upstream `do_isos` gates range adds/removes on
                    // `g% net_iso(id) == 0` (`net/private/net_initialize.f90:545`,
                    // deferred `#1229`), so a range `remove_isos(...)` leaves
                    // already-active isotopes in place, whereas
                    // `do_basic_reactions_for_isos` (`:729-735`) runs reactions.
                    if !self.active_isos.contains(&cid) {
                        self.apply_iso(cid, add_flag);
                    }
                    if add_rxns {
                        self.do_basic_reactions_for_iso(cid)?;
                    }
                }
            }
        }
        Err(NetError::ParseError("unclosed '(' in do_isos".to_string()))
    }

    fn try_pair(
        &mut self,
        in_id: usize,
        out_id: usize,
        op1: &str,
        op2: &str,
    ) -> Result<(), NetError> {
        let nuclides = NuclideCatalog::builtin_ref();
        let n1 = &nuclides
            .get_by_id(in_id)
            .ok_or_else(|| {
                NetError::InvalidReactionOrIso(format!("id={in_id}"))
            })?
            .name;
        let n2 = &nuclides
            .get_by_id(out_id)
            .ok_or_else(|| {
                NetError::InvalidReactionOrIso(format!("id={out_id}"))
            })?
            .name;
        let r1 = format!("r_{n1}_{op1}_{n2}");
        let ok1 = self.add_reaction_by_name(&r1).is_ok();
        if !op2.is_empty() {
            let r2 = format!("r_{n2}_{op2}_{n1}");
            let ok2 = self.add_reaction_by_name(&r2).is_ok();
            // `if (ir > 0) reverse_reaction_id(ir) = r_ir` and
            // `if (r_ir > 0) reverse_reaction_id(r_ir) = ir`, where a
            // reaction that could not be added is `0`
            // (`net/private/net_initialize.f90:806-807`, and each pair after).
            if ok1 {
                self.reverse_writes
                    .push((r1.clone(), ok2.then(|| r2.clone())));
            }
            if ok2 {
                self.reverse_writes.push((r2, ok1.then_some(r1)));
            }
        } else if ok1 && op1 == "wk-he4" {
            // `if (ir > 0) reverse_reaction_id(ir) = 0`
            // (`net/private/net_initialize.f90:941-946`).
            self.reverse_writes.push((r1, None));
        }
        Ok(())
    }

    fn do_basic_reactions_for_iso(
        &mut self,
        id: usize,
    ) -> Result<(), NetError> {
        let nuclides = NuclideCatalog::builtin_ref();
        let e = nuclides.get_by_id(id).ok_or_else(|| {
            NetError::InvalidReactionOrIso(format!("id={id}"))
        })?;
        let z = e.z as isize;
        let n = e.n as isize;
        let req_iso = |name: &str| {
            nuclides
                .get_nuclide_index(name)
                .ok_or_else(|| NetError::InvalidReactionOrIso(name.to_string()))
        };
        let ineut = req_iso("neut")?;
        let ih1 = req_iso("h1")?;
        let ih2 = req_iso("h2")?;
        let ihe4 = req_iso("he4")?;
        let ib8 = req_iso("b8")?;
        let ial26_1 = req_iso("al26-1")?;
        let ial26_2 = req_iso("al26-2")?;

        // Special-case multi-body and non-pattern reactions from upstream
        // `net/private/net_initialize.f90:756-799` (`special_loop`).
        for spec in SPECIAL_CASE_REACTIONS {
            if !spec.reactants.contains(&e.name.as_str()) {
                continue;
            }
            let mut all_active = true;
            for &rname in spec.reactants {
                let rid = req_iso(rname)?;
                if !self.active_isos.contains(&rid) {
                    all_active = false;
                    break;
                }
            }
            if !all_active {
                continue;
            }
            self.add_reaction_by_name(spec.r1)?;
            // `net/private/net_initialize.f90:786-797`.
            if spec.r2.is_empty() {
                self.reverse_writes.push((spec.r1.to_string(), None));
            } else {
                self.add_reaction_by_name(spec.r2)?;
                self.reverse_writes
                    .push((spec.r1.to_string(), Some(spec.r2.to_string())));
                self.reverse_writes
                    .push((spec.r2.to_string(), Some(spec.r1.to_string())));
            }
        }

        let get_active = |z2: isize, n2: isize, active: &HashSet<usize>| {
            if z2 < 0 || n2 < 0 {
                return None;
            }
            let cid = nuclides.lookup_zn_isomeric_state(
                z2 as usize,
                n2 as usize,
                0,
            )?;
            active.contains(&cid).then_some(cid)
        };

        if self.active_isos.contains(&ih1) {
            if let Some(other) = get_active(z - 1, n, &self.active_isos) {
                self.try_pair(other, id, "pg", "gp")?;
            }
            if let Some(other) = get_active(z + 1, n, &self.active_isos) {
                self.try_pair(id, other, "pg", "gp")?;
            }
        }
        if self.active_isos.contains(&ihe4) {
            if id == ib8 {
                // Upstream net_initialize.f90:821-825 treats failure as fatal.
                self.add_reaction_by_name("r_b8_wk_he4_he4")?;
            }
            if let Some(other) = get_active(z - 2, n - 2, &self.active_isos) {
                self.try_pair(other, id, "ag", "ga")?;
            }
            if let Some(other) = get_active(z + 2, n + 2, &self.active_isos) {
                self.try_pair(id, other, "ag", "ga")?;
            }
        }
        if self.active_isos.contains(&ih1)
            && self.active_isos.contains(&ihe4)
            && id != ihe4
        {
            if let Some(other) = get_active(z - 1, n - 2, &self.active_isos) {
                self.try_pair(other, id, "ap", "pa")?;
            }
            if let Some(other) = get_active(z + 1, n + 2, &self.active_isos) {
                self.try_pair(id, other, "ap", "pa")?;
            }
        }
        if id != ih1
            && self.active_isos.contains(&ih1)
            && self.active_isos.contains(&ineut)
        {
            if let Some(other) = get_active(z - 1, n + 1, &self.active_isos) {
                self.try_pair(id, other, "np", "pn")?;
            }
            if id != ineut {
                if let Some(other) = get_active(z + 1, n - 1, &self.active_isos)
                {
                    self.try_pair(other, id, "np", "pn")?;
                }
            }
        }
        if id != ihe4
            && self.active_isos.contains(&ihe4)
            && self.active_isos.contains(&ineut)
        {
            if let Some(other) = get_active(z - 2, n - 1, &self.active_isos) {
                if other != ihe4 {
                    self.try_pair(id, other, "na", "an")?;
                }
            }
            if let Some(other) = get_active(z + 2, n + 1, &self.active_isos) {
                if other != ihe4 {
                    self.try_pair(other, id, "na", "an")?;
                }
            }
        }
        if self.active_isos.contains(&ineut) && id != ih2 {
            if let Some(other) = get_active(z, n - 1, &self.active_isos) {
                self.try_pair(other, id, "ng", "gn")?;
            }
        }
        if let Some(other) = get_active(z - 1, n + 1, &self.active_isos) {
            self.try_pair(id, other, "wk", "wk-minus")?;
        }
        if let Some(other) = get_active(z + 1, n - 1, &self.active_isos) {
            self.try_pair(other, id, "wk", "wk-minus")?;
        }
        // Upstream `net/private/net_initialize.f90:933-951` literally passes
        // `'wk-h1'` and `'wk-he4'` (hyphenated), which fail lookup against
        // `_wk_h1_` / `_wk_he4_` reaclib handles and silently cycle; keep
        // verbatim for strict MESA 26.4.1 parity.
        if self.active_isos.contains(&ih1) {
            if let Some(other) = get_active(z - 2, n + 1, &self.active_isos) {
                self.try_pair(id, other, "wk-h1", "")?;
            }
            if let Some(other) = get_active(z + 2, n - 1, &self.active_isos) {
                self.try_pair(other, id, "wk-h1", "")?;
            }
        }
        if self.active_isos.contains(&ihe4) {
            if let Some(other) = get_active(z - 3, n - 1, &self.active_isos) {
                self.try_pair(id, other, "wk-he4", "")?;
            }
            if let Some(other) = get_active(z + 3, n + 1, &self.active_isos) {
                self.try_pair(other, id, "wk-he4", "")?;
            }
        }
        // Al-26 ground/isomer internal transitions (`net_initialize.f90:954-960`).
        if id == ial26_1 {
            self.add_reaction_by_name("r_al26-1_to_al26-2")?;
        } else if id == ial26_2 {
            self.add_reaction_by_name("r_al26-2_to_al26-1")?;
        }
        Ok(())
    }

    fn apply_iso(&mut self, cid: usize, add_flag: bool) {
        if add_flag {
            self.active_isos.insert(cid);
        } else {
            self.active_isos.remove(&cid);
            self.active_reactions.retain(|_, info| {
                let in_match = (0..info.num_in)
                    .any(|k| usize::from(info.in_iso[k]) == cid);
                let out_match = (0..info.num_out)
                    .any(|k| usize::from(info.out_iso[k]) == cid);
                !(in_match || out_match)
            });
        }
    }

    fn do_reactions(
        &mut self,
        tokens: &[NetToken],
        idx: &mut usize,
        add_flag: bool,
    ) -> Result<(), NetError> {
        if tokens.get(*idx) != Some(&NetToken::LParen) {
            return Err(NetError::ParseError("expected '('".to_string()));
        }
        *idx += 1;
        while *idx < tokens.len() {
            if tokens[*idx] == NetToken::RParen {
                *idx += 1;
                return Ok(());
            }
            if tokens[*idx] == NetToken::Comma {
                *idx += 1;
                continue;
            }
            let NetToken::Name(rname) = &tokens[*idx] else {
                return Err(NetError::ParseError(
                    "expected reaction name".to_string(),
                ));
            };
            *idx += 1;
            if add_flag {
                self.add_reaction_by_name(rname)?;
            } else if self.active_reactions.remove(rname.as_str()).is_none()
                && spyres_rates::RatesCatalog::builtin()
                    .reaction_id_by_name(rname)
                    .is_none()
            {
                return Err(NetError::InvalidReactionOrIso(format!(
                    "remove: unknown reaction name '{rname}'"
                )));
            }
        }
        Err(NetError::ParseError(
            "unclosed '(' in do_reactions".to_string(),
        ))
    }

    pub(crate) fn add_reaction_by_name(
        &mut self,
        rname: &str,
    ) -> Result<(), NetError> {
        if self.active_reactions.contains_key(rname) {
            return Ok(());
        }
        let id = self.next_dynamic_id;
        let info = synthesize_reaction_info(rname, id)?;
        if info.id == id {
            self.next_dynamic_id += 1;
        }
        self.active_reactions.insert(rname.to_string(), info);
        Ok(())
    }

    /// Constructs a [`ParsedNetDef`] from finished handle isotope and
    /// reaction ID tables (`net_setup_tables` / `alloc_net_general_info`,
    /// `net/private/net_initialize.f90:174-223`).
    pub(crate) fn from_ids(
        chem_ids: &[usize],
        reaction_ids: &[usize],
    ) -> Result<Self, NetError> {
        let cats = spyres_rates::RatesCatalog::builtin();
        let mut def = Self {
            net_filename: String::new(),
            active_isos: chem_ids.iter().copied().collect(),
            active_reactions: HashMap::new(),
            reverse_writes: Vec::new(),
            doing_approx21: false,
            add_co56_to_approx21: false,
            approx21_ye_iso: 0,
            fe56ec_n_neut: 0,
            next_dynamic_id: first_dynamic_reaction_id(),
        };
        for &rid in reaction_ids {
            let rxn = cats
                .reaction_by_id(rid)
                .map_err(|e| NetError::InvalidReactionOrIso(e.to_string()))?;
            def.add_reaction_by_name(&rxn.name)?;
        }
        Ok(def)
    }

    /// Constructs a [`ParsedNetDef`] from explicit isotope and reaction names,
    /// synthesizing any reaction handles not already in the built-in catalog.
    pub fn from_iso_and_reaction_names(
        iso_names: &[&str],
        reaction_names: &[&str],
    ) -> Result<Self, NetError> {
        let nuclides = spyres_chem::NuclideCatalog::builtin_ref();
        let mut def = Self {
            net_filename: String::new(),
            active_isos: HashSet::new(),
            active_reactions: HashMap::new(),
            reverse_writes: Vec::new(),
            doing_approx21: false,
            add_co56_to_approx21: false,
            approx21_ye_iso: 0,
            fe56ec_n_neut: 0,
            next_dynamic_id: first_dynamic_reaction_id(),
        };
        for iso_name in iso_names {
            let cid =
                nuclides.get_nuclide_index(iso_name).ok_or_else(|| {
                    NetError::InvalidReactionOrIso(format!(
                        "unknown isotope {iso_name}"
                    ))
                })?;
            def.active_isos.insert(cid);
        }
        for rname in reaction_names {
            def.add_reaction_by_name(rname)?;
        }
        Ok(def)
    }
}
