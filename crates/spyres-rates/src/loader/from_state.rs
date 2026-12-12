// SPDX-License-Identifier: GPL-3.0-or-later
//! [`RatesCatalog`] from MESA's own `data/rates_data` files, read by the
//! faithful `rates_init` port ([`RatesState`]).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use spyres_chem::NuclideCatalog;

use super::{RatesCatalog, SuzukiTable, WeakTable};
use crate::rates_state::{
    MesaDirs, RatesInitError, RatesState, SuzukiRateTable, WeakRateTableEntry,
};
use crate::raw_rate_case::{
    jina_handles, rate_fcn, select_case, RateFcn, RawRateCase,
};
use crate::raw_rates::RateTable1D;
use crate::types::{RatesError, ReaclibTerm, ReactionInfo};

fn init_err(e: &RatesInitError) -> RatesError {
    RatesError::InvalidTableData(format!("rates_init: {e}"))
}

/// Runs `rates_init` (`rates/public/rates_lib.f90:34-96`) on the
/// `rates_data` directory under `mesa_data_dir` with star's default
/// controls (`star/defaults/star_job.defaults`: `reactions.list`, the
/// default REACLIB file, `rate_tables`, no special weak rates), then
/// `private_load_suzuki_tables` (`rates/private/suzuki_tables.f90:367-553`),
/// which upstream runs when `use_suzuki_weak_rates` is set, and
/// `read_raw_rates_records`, which `net_setup_tables` runs.
///
/// The rate-table directory is given as the absolute path that
/// `init_raw_rates_records` falls back to when the run directory has no
/// `rate_tables/rate_list.txt` (`rates_initialize.f90:533-552`); a
/// case-local table directory is applied by the star module. Caches are not
/// read or written (`rates_use_cache = .false.`): they hold the same values
/// as the files they are made from.
///
/// # Errors
/// The first failing `rates_init` step.
pub fn default_rates_state(
    mesa_data_dir: &Path,
    nuclides: &NuclideCatalog,
) -> Result<RatesState, RatesError> {
    let mut st = RatesState::new(MesaDirs {
        mesa_data_dir: mesa_data_dir.to_string_lossy().into_owned(),
        mesa_caches_dir: String::new(),
        mesa_temp_caches_dir: String::new(),
        use_mesa_temp_cache: false,
        work_dir: PathBuf::from("."),
    });
    st.rates_use_cache = false;
    let tables = mesa_data_dir.join("rates_data").join("rate_tables");
    st.rates_init(
        "reactions.list",
        "",
        &tables.to_string_lossy(),
        false,
        false,
        "",
        "",
        "",
        nuclides,
    )
    .map_err(|e| init_err(&e))?;
    st.private_load_suzuki_tables(nuclides)
        .map_err(|e| init_err(&e))?;
    // `net_setup_tables` -> `read_raw_rates_records` (`net/public/
    // net_lib.f90:341`, `rates_initialize.f90:519-629`).
    st.init_raw_rates_records(nuclides)
        .map_err(|e| init_err(&e))?;
    Ok(st)
}

/// `(op_code, is_reverse, target_handle)` of [`ReactionInfo`] for the
/// branch `set_raw_rate` takes (`rates/private/raw_rates.f90:84-118,
/// 121-770`).
fn dispatch(
    st: &RatesState,
    ir: usize,
    name: &str,
) -> Result<(u8, bool, String), RatesError> {
    if st.raw_rates_records[ir - 1].use_rate_table {
        return Ok((1, false, name.to_string()));
    }
    let (fname, reverse) = match select_case(name) {
        RawRateCase::Null => return Ok((2, false, name.to_string())),
        RawRateCase::Default => return Ok((0, false, name.to_string())),
        RawRateCase::Do1(f) => (f, false),
        RawRateCase::Do1Reverse(f) => (f, true),
    };
    Ok(match rate_fcn(fname)? {
        RateFcn::Analytic(code) => (code, reverse, name.to_string()),
        RateFcn::Fe54aJina => (30, reverse, name.to_string()),
        RateFcn::O16o16Jina => (31, reverse, name.to_string()),
        RateFcn::Jina { ins, outs, swapped } => {
            // `try1_reaclib_*` finds a handle through `reaction_dict` only
            // (`reaclib_eval.f90:239-267`); the fallback exchanges the
            // rates (`ratelib.f90:3733-3849`).
            let (first, second) = jina_handles(ins, outs)?;
            let take_rr = reverse != swapped;
            if st.reaclib_index(&first) > 0 {
                (29, take_rr, first)
            } else {
                (29, !take_rr, second)
            }
        }
    })
}

fn u16_id(v: i32) -> u16 {
    u16::try_from(v).unwrap_or(0)
}

fn u8_count(v: i32) -> u8 {
    u8::try_from(v).unwrap_or(0)
}

/// The reactions `1..=rates_reaction_id_max` as [`ReactionInfo`].
fn reactions(st: &RatesState) -> Result<Vec<ReactionInfo>, RatesError> {
    let mut out = Vec::with_capacity(st.rates_reaction_id_max);
    for ir in 1..=st.rates_reaction_id_max {
        let x = ir - 1;
        let name = st.reaction_name[x]
            .as_deref()
            .unwrap_or_default()
            .trim_end()
            .to_string();
        let (op_code, is_reverse, target_handle) = dispatch(st, ir, &name)?;
        let inp = st.reaction_inputs[x];
        let outp = st.reaction_outputs[x];
        let in_num = [u8_count(inp[0]), u8_count(inp[2]), u8_count(inp[4])];
        let in_iso = [u16_id(inp[1]), u16_id(inp[3]), u16_id(inp[5])];
        let out_num = [u8_count(outp[0]), u8_count(outp[2]), u8_count(outp[4])];
        let out_iso = [u16_id(outp[1]), u16_id(outp[3]), u16_id(outp[5])];
        let [ye, rho] = st.reaction_ye_rho_exponents[x];
        let sc = st.reaction_screening_info[x];
        let wk = st.weak_reaction_info[x];
        out.push(ReactionInfo {
            id: ir,
            name,
            op_code,
            is_reverse,
            target_handle,
            num_in: in_num.iter().filter(|&&c| c > 0).count(),
            in_num,
            in_iso,
            num_out: out_num.iter().filter(|&&c| c > 0).count(),
            out_num,
            out_iso,
            ye_exp: i8::try_from(ye).unwrap_or(0),
            rho_exp: i8::try_from(rho).unwrap_or(0),
            category: u8::try_from(st.reaction_categories[x]).unwrap_or(0),
            screening_isos: [u16_id(sc[0]), u16_id(sc[1]), u16_id(sc[2])],
            weak_isos: [u16_id(wk[0]), u16_id(wk[1])],
            std_q: st.std_reaction_qs[x],
            std_qneu: st.std_reaction_neu_qs[x],
            weak_lowt_rate: st.weak_low_t_rate[x],
            info: st.reaction_info[x].trim_end().to_string(),
        });
    }
    Ok(out)
}

/// The tables of the reactions with `use_rate_table`, read as
/// `get_interp_table` reads them (`rates/private/raw_rates.f90:944-1017`).
fn rate_tables(
    st: &RatesState,
) -> Result<HashMap<usize, RateTable1D>, RatesError> {
    let mut out = HashMap::new();
    for (x, rec) in st.raw_rates_records.iter().enumerate() {
        if !rec.use_rate_table {
            continue;
        }
        let dir = Path::new(st.rates_table_dir.trim_end());
        let table =
            RateTable1D::from_file(&dir.join(rec.rate_fname.trim_end()))?;
        out.insert(x + 1, table);
    }
    Ok(out)
}

/// The REACLIB rates of `extract_rates_from_reaclib` keyed by forward handle
/// (`is_reverse = false`) and by reverse handle (`true`); consecutive
/// entries with one handle form one reaction
/// (`do_reaclib_indices_for_reaction`, `reaclib_eval.f90:239-267`).
fn reaclib_handles(
    st: &RatesState,
) -> Result<HashMap<String, (bool, Vec<ReaclibTerm>)>, RatesError> {
    let rates = st.reaclib_rates.as_ref().ok_or_else(|| {
        RatesError::InvalidTableData("rates_init left no REACLIB rates".into())
    })?;
    let d = &rates.data;
    let rev = &rates.rev;
    let term = |i: usize| ReaclibTerm {
        chapter: u8::try_from(d.chapter[i]).unwrap_or(0),
        rflag: u8::try_from(u32::from(d.reaction_flag[i])).unwrap_or(b'-'),
        inv_exp: i8::try_from(rev.inverse_exp[i]).unwrap_or(0),
        coeffs: d.coefficients[i],
        inv_c1: rev.inverse_coefficients[i][0],
        inv_c2: rev.inverse_coefficients[i][1],
        inv_part: rev.inverse_part[i],
    };
    let mut out: HashMap<String, (bool, Vec<ReaclibTerm>)> = HashMap::new();
    for (handles, is_rev) in
        [(&d.reverse_handle, true), (&d.reaction_handle, false)]
    {
        let mut i = 0;
        while i < handles.len() {
            let h = handles[i].trim_end().to_string();
            let mut terms = vec![term(i)];
            let mut j = i + 1;
            while j < handles.len() && handles[j].trim_end() == h {
                terms.push(term(j));
                j += 1;
            }
            // Weaklib entries have no reverse handle
            // (`reaclib_input.f90:291`).
            if !h.is_empty() {
                out.insert(h, (is_rev, terms));
            }
            i = j;
        }
    }
    Ok(out)
}

/// `weak_info.list` keyed by the `chem_id`s of its isotope pair.
fn weak_info(
    st: &RatesState,
    nuclides: &NuclideCatalog,
) -> HashMap<(u16, u16), (f64, f64)> {
    let mut out = HashMap::new();
    let Some(dict) = st.weak_info_list_dict.as_ref() else {
        return out;
    };
    for (key, j) in dict.entries() {
        let mut it = key.split_whitespace();
        let (Some(l), Some(r)) = (it.next(), it.next()) else {
            continue;
        };
        // MESA names the `al26` isomers `al-6` and `al*6`
        // (`chem/public/chem_def.f90:119`); the catalog uses `al26-1` and
        // `al26-2`, as `load_weak_data` does.
        let iso = |s: &str| {
            match s {
                "al-6" => "al26-1",
                "al*6" => "al26-2",
                _ => s,
            }
            .to_string()
        };
        let (l, r) = (iso(l), iso(r));
        let (Some(li), Some(ri)) = (
            nuclides.get_nuclide_index(&l),
            nuclides.get_nuclide_index(&r),
        ) else {
            continue;
        };
        let Ok(j) = usize::try_from(j) else { continue };
        let (Ok(li), Ok(ri)) = (u16::try_from(li), u16::try_from(ri)) else {
            continue;
        };
        out.insert(
            (li, ri),
            (
                st.weak_info_list_halflife[j - 1],
                st.weak_info_list_qneu[j - 1],
            ),
        );
    }
    out
}

/// The weak tables `1..=num_weak_reactions`, `data(1, :, :, :)` of each.
fn weak_tables(
    st: &RatesState,
    nuclides: &NuclideCatalog,
) -> Result<Vec<WeakTable>, RatesError> {
    let mut out = Vec::with_capacity(st.num_weak_reactions);
    for i in 0..st.num_weak_reactions {
        let Some(WeakRateTableEntry::Weaklib(t)) =
            st.weak_reactions_tables[i].as_ref()
        else {
            return Err(RatesError::InvalidTableData(format!(
                "weak table {} unset",
                i + 1
            )));
        };
        let (nt, nr) = (t.num_t9, t.num_ly_e_rho);
        let grid = |ii: usize| -> Vec<f64> {
            let mut v = Vec::with_capacity(nt * nr);
            for n in 0..nt {
                for j in 0..nr {
                    v.push(t.data[t.index(0, n, j, ii)]);
                }
            }
            v
        };
        let lhs_name = st.weak_lhs_nuclide_name[i].trim_end().to_string();
        let rhs_name = st.weak_rhs_nuclide_name[i].trim_end().to_string();
        let lhs_id = u16_id(st.weak_lhs_nuclide_id[i]);
        let rhs_id = u16_id(st.weak_rhs_nuclide_id[i]);
        let q_tot = match (
            nuclides.get_by_id(usize::from(lhs_id)),
            nuclides.get_by_id(usize::from(rhs_id)),
        ) {
            (Some(l), Some(r)) => l.mass_excess - r.mass_excess,
            _ => 0.0,
        };
        out.push(WeakTable {
            id: i + 1,
            lhs_id,
            rhs_id,
            lhs_name,
            rhs_name,
            q_tot,
            t9s: t.t9s.clone(),
            lyerhos: t.ly_e_rhos.clone(),
            ldecay: grid(0),
            lcapture: grid(1),
            lneutrino: grid(2),
        });
    }
    Ok(out)
}

/// The Suzuki tables keyed by their isotope names.
fn suzuki(
    st: &RatesState,
    nuclides: &NuclideCatalog,
) -> HashMap<(String, String), SuzukiTable> {
    let mut out = HashMap::new();
    for (i, t) in st.suzuki_reactions_tables.iter().enumerate() {
        let lhs = st.suzuki_lhs_nuclide_name[i].trim_end().to_string();
        let rhs = st.suzuki_rhs_nuclide_name[i].trim_end().to_string();
        let lid = nuclides
            .get_nuclide_index(&lhs)
            .and_then(|v| u16::try_from(v).ok())
            .unwrap_or(0);
        let rid = nuclides
            .get_nuclide_index(&rhs)
            .and_then(|v| u16::try_from(v).ok())
            .unwrap_or(0);
        let q_tot = match (
            nuclides.get_by_id(usize::from(lid)),
            nuclides.get_by_id(usize::from(rid)),
        ) {
            (Some(l), Some(r)) => l.mass_excess - r.mass_excess,
            _ => 0.0,
        };
        let grid = |k: usize, has: bool| -> Vec<f64> {
            if !has {
                return Vec::new();
            }
            let mut v = Vec::with_capacity(t.num_t * t.num_ly_e_rho);
            for it in 0..t.num_t {
                for ir in 0..t.num_ly_e_rho {
                    v.push(t.data[t.index(it, ir, k)]);
                }
            }
            v
        };
        out.insert(
            (lhs, rhs),
            SuzukiTable {
                lhs_id: lid,
                rhs_id: rid,
                q_tot,
                logts: t.log_ts.clone(),
                lyerhos: t.ly_e_rhos.clone(),
                has_decay: t.has_decay_data,
                has_capture: t.has_capture_data,
                decay_rate: grid(
                    SuzukiRateTable::I_DECAY_RATE,
                    t.has_decay_data,
                ),
                decay_nu: grid(SuzukiRateTable::I_DECAY_NU, t.has_decay_data),
                capture_rate: grid(
                    SuzukiRateTable::I_CAPTURE_RATE,
                    t.has_capture_data,
                ),
                capture_nu: grid(
                    SuzukiRateTable::I_CAPTURE_NU,
                    t.has_capture_data,
                ),
            },
        );
    }
    out
}

/// [`RatesCatalog`] from `rates_data` under `mesa_data_dir`.
///
/// # Errors
/// A failing `rates_init` step, an unreadable rate table, or a `set_raw_rate`
/// routine name without a [`rate_fcn`] entry.
pub fn catalog_from_data_dir(
    mesa_data_dir: &Path,
    nuclides: &NuclideCatalog,
) -> Result<RatesCatalog, RatesError> {
    let st = default_rates_state(mesa_data_dir, nuclides)?;
    let reactions = reactions(&st)?;
    let reaction_by_name =
        reactions.iter().map(|r| (r.name.clone(), r.id)).collect();
    let rate_tables = rate_tables(&st)?
        .into_iter()
        .map(|(k, t)| (k, (t.t8s, t.f1)))
        .collect();
    let weak_tables = weak_tables(&st, nuclides)?;
    let weak_pair_map = weak_tables
        .iter()
        .enumerate()
        .map(|(i, w)| ((w.lhs_name.clone(), w.rhs_name.clone()), i))
        .collect();
    Ok(RatesCatalog {
        reactions,
        reaction_by_name,
        rate_tables,
        reaclib_handles: reaclib_handles(&st)?,
        weak_info: weak_info(&st, nuclides),
        weak_tables,
        weak_pair_map,
        suzuki_pair_map: suzuki(&st, nuclides),
        reaclib_index: reaclib_index(&st),
    })
}

/// The `reaclib_rates` lookups behind the lazy caches of
/// `rates/private/raw_rates.f90:1032-1120` (#1656).
fn reaclib_index(st: &RatesState) -> super::ReaclibIndex {
    let mut out = super::ReaclibIndex::default();
    let Some(rates) = st.reaclib_rates.as_ref() else {
        return out;
    };
    let d = &rates.data;
    out.handle_at = d
        .reaction_handle
        .iter()
        .map(|h| h.trim_end().to_string())
        .collect();
    let mut seen = std::collections::HashSet::new();
    for h in d.reaction_handle.iter().chain(&d.reverse_handle) {
        let h = h.trim_end();
        if h.is_empty() || !seen.insert(h) {
            continue;
        }
        let rev = st.reaclib_reverse(h);
        if rev > 0 {
            out.reverse_index.entry(h.to_string()).or_insert(rev);
        }
        if let Some(range) = st.do_reaclib_indices_for_reaction(h) {
            out.forward_range.entry(h.to_string()).or_insert(range);
        }
    }
    out
}
