// SPDX-License-Identifier: GPL-3.0-or-later
//! Embedded and ASCII `.states` / `.transitions` tables for special
//! electron-capture rates (`rates/private/load_ecapture.f90`).

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::OnceLock;

use spyres_chem::NuclideCatalog;

use crate::types::RatesError;

const AIC_STATES_SRC: &str = include_str!("../../data/aic.states");
const AIC_TRANSITIONS_SRC: &str = include_str!("../../data/aic.transitions");
const MAX_NUM_ECAPTURE_NUCLEI: usize = 25;
const MAX_NUM_ECAPTURE_STATES: usize = 25;
const MAX_NUM_ECAPTURE_REACTIONS: usize = 25;
const MAX_NUM_ECAPTURE_TRANSITIONS: usize = 25;

fn next_header_line<'a>(lines: &mut std::str::Lines<'a>) -> Option<&'a str> {
    // `rates/private/load_ecapture.f90:92,241`: skip lines containing `!` or
    // blank lines only while scanning for the next block header.
    lines.find(|line| !line.contains('!') && !line.trim().is_empty())
}

fn push_expanded_list_item<'a>(tok: &'a str, out: &mut Vec<Option<&'a str>>) {
    if tok.is_empty() {
        out.push(None);
        return;
    }
    if let Some((rep_s, val_s)) = tok.split_once('*') {
        if !rep_s.is_empty() && rep_s.bytes().all(|b| b.is_ascii_digit()) {
            if let Ok(rep) = rep_s.parse::<usize>() {
                if rep > 0 {
                    let item = (!val_s.is_empty()).then_some(val_s);
                    out.resize(out.len() + rep, item);
                    return;
                }
            }
        }
    }
    out.push(Some(tok));
}

fn push_list_tokens<'a>(line: &'a str, out: &mut Vec<Option<&'a str>>) -> bool {
    let b = line.as_bytes();
    let mut i = 0_usize;
    while i < b.len() {
        while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\r') {
            i += 1;
        }
        if i >= b.len() {
            break;
        }
        if b[i] == b'/' {
            return true;
        }
        if b[i] == b',' {
            // Leading or consecutive comma denotes a Fortran null value.
            out.push(None);
            i += 1;
            continue;
        }
        let start = i;
        while i < b.len() && !matches!(b[i], b' ' | b'\t' | b'\r' | b',' | b'/')
        {
            i += 1;
        }
        push_expanded_list_item(&line[start..i], out);
        while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\r') {
            i += 1;
        }
        if i < b.len() && b[i] == b',' {
            i += 1;
        }
    }
    false
}

fn read_header_tokens<'a>(
    lines: &mut std::str::Lines<'a>,
) -> Option<Vec<&'a str>> {
    let hdr_line = next_header_line(lines)?;
    let mut toks = Vec::with_capacity(4);
    let _ = push_list_tokens(hdr_line, &mut toks);
    Some(toks.into_iter().flatten().collect())
}

fn read_list_row<'a>(
    lines: &mut std::str::Lines<'a>,
    count: usize,
) -> Option<Vec<Option<&'a str>>> {
    let mut toks = Vec::with_capacity(count);
    while toks.len() < count {
        let line = lines.next()?;
        if push_list_tokens(line, &mut toks) {
            break;
        }
    }
    toks.resize(count, None);
    Some(toks)
}

fn parse_ecapture_f64(tok: &str) -> Result<f64, RatesError> {
    if tok.is_empty() || tok.contains([',', '/']) {
        return Err(RatesError::InvalidTableData(format!(
            "invalid ecapture float '{tok}'"
        )));
    }
    spyres_math::str_to_double(tok).map_err(|_| {
        RatesError::InvalidTableData(format!("invalid ecapture float '{tok}'"))
    })
}

/// Nuclear level schemes and weak transition $\log ft$ tables loaded from MESA
/// `.states` / `.transitions` files (`rates/private/load_ecapture.f90`).
///
/// The built-in singleton embeds upstream MESA `26.4.1`'s `wd_aic`
/// (`aic.states` and `aic.transitions`) catalog, which is a strict superset
/// of `rates/test/test_special.{states,transitions}`.
#[derive(Debug, Clone)]
pub struct EcaptureTables {
    states: HashMap<String, Vec<(f64, f64)>>,
    trans: HashMap<(String, String), Vec<(isize, isize, f64)>>,
}

static BUILTIN_ECAPTURE: OnceLock<EcaptureTables> = OnceLock::new();

impl EcaptureTables {
    /// Returns the built-in [`EcaptureTables`] parsed from `aic.states` and
    /// `aic.transitions`.
    #[must_use]
    pub fn builtin() -> &'static Self {
        BUILTIN_ECAPTURE.get_or_init(|| {
            Self::from_str_pair(AIC_STATES_SRC, AIC_TRANSITIONS_SRC)
                .expect("built-in aic.states / aic.transitions must parse")
        })
    }

    /// Parses special weak states and transitions tables from in-memory MESA
    /// `.states` and `.transitions` file text (`load_ecapture.f90`).
    ///
    /// # Errors
    /// Returns [`RatesError::InvalidTableData`] if syntax, counts, numeric
    /// fields, or 1-based state indices are malformed.
    pub fn from_str_pair(
        states_src: &str,
        trans_src: &str,
    ) -> Result<Self, RatesError> {
        let nuclides = NuclideCatalog::builtin_ref();
        let mut st_lines = states_src.lines();
        let mut states: HashMap<String, Vec<(f64, f64)>> = HashMap::new();
        let mut num_nuclei = 0_usize;
        let mut prev_ei: Option<f64> = None;
        let mut prev_ji: Option<f64> = None;
        while let Some(hdr) = read_header_tokens(&mut st_lines) {
            let [iso_s, n_tok, ..] = hdr.as_slice() else {
                break;
            };
            let Ok(nstates_signed) = n_tok.parse::<isize>() else {
                break;
            };
            if num_nuclei + 1 >= MAX_NUM_ECAPTURE_NUCLEI {
                return Err(RatesError::InvalidTableData(String::from(
                    "failed trying to read special_weak_states_file -- too many nuclei?",
                )));
            }
            if nstates_signed > MAX_NUM_ECAPTURE_STATES as isize {
                return Err(RatesError::InvalidTableData(format!(
                    "ecapture: too many states ({nstates_signed} > {MAX_NUM_ECAPTURE_STATES}) for '{iso_s}'"
                )));
            }
            let nstates = usize::try_from(nstates_signed).unwrap_or(0);
            let iso = (*iso_s).to_string();
            if nuclides.get_nuclide_index(&iso).is_none() {
                return Err(RatesError::InvalidTableData(format!(
                    "ecapture FATAL ERROR: unknown nuclide {iso}"
                )));
            }
            num_nuclei += 1;
            let mut levels = Vec::with_capacity(nstates);
            // `load_ecapture.f90:53,127-135`: list-directed reads retain prior
            // subroutine locals `Ei, Ji` on `,,` / `/`, join blank/wrapped
            // records without skipping `!`, and exit the block on parse error.
            for _ in 0..nstates {
                let Some(dtoks) = read_list_row(&mut st_lines, 2) else {
                    break;
                };
                let e = match dtoks[0] {
                    Some(tok) => match parse_ecapture_f64(tok) {
                        Ok(v) => v,
                        Err(_) => break,
                    },
                    None => prev_ei.ok_or_else(|| {
                        RatesError::InvalidTableData(format!(
                            "ecapture states null item reads unset local Ei for '{iso}' (#1857)"
                        ))
                    })?,
                };
                prev_ei = Some(e);
                let j = match dtoks[1] {
                    Some(tok) => match parse_ecapture_f64(tok) {
                        Ok(v) => v,
                        Err(_) => break,
                    },
                    None => prev_ji.ok_or_else(|| {
                        RatesError::InvalidTableData(format!(
                            "ecapture states null item reads unset local Ji for '{iso}' (#1857)"
                        ))
                    })?,
                };
                prev_ji = Some(j);
                levels.push((e, j));
            }
            states.insert(iso, levels);
        }
        if num_nuclei == 0 {
            return Err(RatesError::InvalidTableData(String::from(
                "failed trying to read special_weak_states_file -- no nuclei?",
            )));
        }

        let mut tr_lines = trans_src.lines();
        let mut trans: HashMap<(String, String), Vec<(isize, isize, f64)>> =
            HashMap::new();
        let mut num_reactions = 0_usize;
        let mut total_transitions = 0_usize;
        let mut prev_si: Option<isize> = None;
        let mut prev_sf: Option<isize> = None;
        let mut prev_logft: Option<f64> = None;
        while let Some(hdr) = read_header_tokens(&mut tr_lines) {
            let [lhs_s, rhs_s, n_tok, ..] = hdr.as_slice() else {
                break;
            };
            let Ok(ntrans_signed) = n_tok.parse::<isize>() else {
                break;
            };
            if num_reactions + 1 >= MAX_NUM_ECAPTURE_REACTIONS {
                return Err(RatesError::InvalidTableData(String::from(
                    "failed trying to read special_weak_transitions_file -- too many reactions?",
                )));
            }
            let lhs = (*lhs_s).to_string();
            let rhs = (*rhs_s).to_string();
            if nuclides.get_nuclide_index(&lhs).is_none() {
                return Err(RatesError::InvalidTableData(format!(
                    "ecapture FATAL ERROR: unknown nuclide {lhs}"
                )));
            }
            if nuclides.get_nuclide_index(&rhs).is_none() {
                return Err(RatesError::InvalidTableData(format!(
                    "ecapture FATAL ERROR: unknown nuclide {rhs}"
                )));
            }
            let ntrans = usize::try_from(ntrans_signed).unwrap_or(0);
            if total_transitions + ntrans
                > MAX_NUM_ECAPTURE_REACTIONS * MAX_NUM_ECAPTURE_TRANSITIONS
            {
                return Err(RatesError::InvalidTableData(format!(
                    "ecapture: too many transitions for '{lhs}->{rhs}'"
                )));
            }
            num_reactions += 1;
            total_transitions += ntrans;
            let mut items = Vec::with_capacity(ntrans);
            // `load_ecapture.f90:200,286-295`: list-directed reads retain
            // prior subroutine locals `Si, Sf, logft` on `,,` / `/`, load
            // signed integers verbatim without load-time bounds checks
            // (`eval_ecapture` checks them on use, #1857), and exit the block
            // on parse error (`ierr = 0; exit`).
            for _ in 0..ntrans {
                let Some(dtoks) = read_list_row(&mut tr_lines, 3) else {
                    break;
                };
                let si = match dtoks[0] {
                    Some(tok) => match tok.parse::<isize>() {
                        Ok(v) => v,
                        Err(_) => break,
                    },
                    None => prev_si.ok_or_else(|| {
                        RatesError::InvalidTableData(format!(
                            "ecapture transitions null item reads unset local Si for '{lhs}->{rhs}' (#1857)"
                        ))
                    })?,
                };
                prev_si = Some(si);
                let sf = match dtoks[1] {
                    Some(tok) => match tok.parse::<isize>() {
                        Ok(v) => v,
                        Err(_) => break,
                    },
                    None => prev_sf.ok_or_else(|| {
                        RatesError::InvalidTableData(format!(
                            "ecapture transitions null item reads unset local Sf for '{lhs}->{rhs}' (#1857)"
                        ))
                    })?,
                };
                prev_sf = Some(sf);
                let logft = match dtoks[2] {
                    Some(tok) => match parse_ecapture_f64(tok) {
                        Ok(v) => v,
                        Err(_) => break,
                    },
                    None => prev_logft.ok_or_else(|| {
                        RatesError::InvalidTableData(format!(
                            "ecapture transitions null item reads unset local logft for '{lhs}->{rhs}' (#1857)"
                        ))
                    })?,
                };
                prev_logft = Some(logft);
                items.push((si, sf, logft));
            }
            trans.insert((lhs, rhs), items);
        }

        if num_reactions == 0 {
            return Err(RatesError::InvalidTableData(String::from(
                "failed trying to read special_weak_transitions_file -- no reactions?",
            )));
        }

        Ok(Self { states, trans })
    }

    /// Loads special weak states and transitions tables from disk files.
    ///
    /// # Errors
    /// Returns [`RatesError::InvalidTableData`] if either file cannot be read
    /// or fails parsing.
    pub fn from_files(
        states_path: impl AsRef<Path>,
        trans_path: impl AsRef<Path>,
    ) -> Result<Self, RatesError> {
        let sp = states_path.as_ref();
        let tp = trans_path.as_ref();
        let states_src = fs::read_to_string(sp).map_err(|e| {
            RatesError::InvalidTableData(format!(
                "failed to read states file {}: {e}",
                sp.display()
            ))
        })?;
        let trans_src = fs::read_to_string(tp).map_err(|e| {
            RatesError::InvalidTableData(format!(
                "failed to read transitions file {}: {e}",
                tp.display()
            ))
        })?;
        Self::from_str_pair(&states_src, &trans_src)
    }

    /// Loads the special weak states and transitions files named by the
    /// `&star_job` controls `special_weak_states_file` and
    /// `special_weak_transitions_file` (`rates/private/load_ecapture.f90:42-325`),
    /// then checks every nuclide name against the chemistry catalog, where
    /// upstream stops with `'ecapture FATAL ERROR: unknown nuclide'`
    /// (`load_ecapture.f90:112-115`, `253-264`).
    ///
    /// # Errors
    /// Returns [`RatesError::InvalidTableData`] if either file cannot be read
    /// (upstream `failed to open special_weak_*_file`, `load_ecapture.f90:66-69`,
    /// `209-213`), fails parsing, contains no nuclei (`load_ecapture.f90:144-148`),
    /// or names a nuclide unknown to the chemistry catalog.
    pub fn load_special_weak_files(
        states_path: impl AsRef<Path>,
        trans_path: impl AsRef<Path>,
    ) -> Result<Self, RatesError> {
        Self::from_files(states_path, trans_path)
    }

    /// Returns the `(Si, Sf, logft)` transitions for `lhs -> rhs`, or `None`
    /// when the pair is absent from the transitions dictionary
    /// (`integer_dict_lookup(ecapture_transitions_number_dict, ...)`,
    /// `rates/private/eval_ecapture.f90:135-140`).
    #[must_use]
    pub fn lookup_transitions(
        &self,
        lhs: &str,
        rhs: &str,
    ) -> Option<&[(isize, isize, f64)]> {
        let key = (lhs.trim().to_string(), rhs.trim().to_string());
        self.trans.get(&key).map(Vec::as_slice)
    }

    /// Returns the `(E, J)` levels of `iso`, or `None` when it is absent from
    /// the states dictionary (`ecapture_states_number_dict`,
    /// `rates/private/eval_ecapture.f90:184-205`).
    #[must_use]
    pub fn lookup_states(&self, iso: &str) -> Option<&[(f64, f64)]> {
        self.states.get(iso.trim()).map(Vec::as_slice)
    }

    /// Returns all parsed nuclear level tables keyed by nuclide name.
    #[must_use]
    pub const fn states(&self) -> &HashMap<String, Vec<(f64, f64)>> {
        &self.states
    }

    /// Returns all parsed `(Si, Sf, logft)` transitions keyed by `(lhs, rhs)`.
    #[must_use]
    pub const fn transitions(
        &self,
    ) -> &HashMap<(String, String), Vec<(isize, isize, f64)>> {
        &self.trans
    }

    /// Resolves `(states_lhs, states_rhs, transitions, z_lhs, z_rhs, q_tot)`
    /// for `(lhs, rhs)` using nuclear mass excesses from [`NuclideCatalog`].
    ///
    /// # Errors
    /// Returns [`RatesError::UnknownWeakPair`] if `(lhs, rhs)` is absent from
    /// either table, or [`RatesError::InvalidTableData`] if either isotope is
    /// missing from [`NuclideCatalog`].
    pub fn pair_data(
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
        let l_key = lhs.trim().to_string();
        let r_key = rhs.trim().to_string();
        let key = (l_key.clone(), r_key.clone());
        let Some(trans) = self.trans.get(&key) else {
            return Err(RatesError::UnknownWeakPair(key.0, key.1));
        };
        let Some(s_lhs) = self.states.get(&key.0) else {
            return Err(RatesError::UnknownWeakPair(key.0, key.1));
        };
        let Some(s_rhs) = self.states.get(&key.1) else {
            return Err(RatesError::UnknownWeakPair(key.0, key.1));
        };
        let nuclides = NuclideCatalog::builtin_ref();
        let id_l = nuclides.get_nuclide_index(&l_key).ok_or_else(|| {
            RatesError::InvalidTableData(format!(
                "unknown lhs nuclide '{l_key}'"
            ))
        })?;
        let id_r = nuclides.get_nuclide_index(&r_key).ok_or_else(|| {
            RatesError::InvalidTableData(format!(
                "unknown rhs nuclide '{r_key}'"
            ))
        })?;
        let n_lhs = nuclides.get_by_id(id_l).ok_or_else(|| {
            RatesError::InvalidTableData(format!("unknown lhs_id {id_l}"))
        })?;
        let n_rhs = nuclides.get_by_id(id_r).ok_or_else(|| {
            RatesError::InvalidTableData(format!("unknown rhs_id {id_r}"))
        })?;
        #[allow(clippy::cast_precision_loss)]
        Ok((
            s_lhs,
            s_rhs,
            trans,
            n_lhs.z as f64,
            n_rhs.z as f64,
            n_lhs.mass_excess - n_rhs.mass_excess,
        ))
    }
}
