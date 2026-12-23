// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired JINA REACLIB wrapper subroutines (`rate_*_jina`) ported from
//! `rates/private/ratelib.f90:119-3491` via `eval_reaclib_handle`.

use spyres_chem::{NuclideCatalog, NuclideEntry};

use crate::ratelib::eval_analytic_rate;
use crate::raw_rates::{eval_reaclib_forward_handle, eval_reaclib_handle};
use crate::tfactors::TFactors;
use crate::types::RatesError;

use super::light_and_cno::rate_pp_fxt;

#[inline]
fn eval_reaclib_or_fallback(
    handle: &str,
    tf: &TFactors,
    fallback: fn(&TFactors) -> (f64, f64),
) -> (f64, f64) {
    match eval_reaclib_handle(handle, tf.t9, true) {
        Ok((fr, _, rr, _)) => (fr, rr),
        Err(_) => fallback(tf),
    }
}

fn lookup_isos<'a>(
    cat: &'a NuclideCatalog,
    names: &[&str],
) -> Result<Vec<&'a NuclideEntry>, RatesError> {
    names
        .iter()
        .map(|name| {
            cat.get_by_name(name)
                .ok_or_else(|| RatesError::UnknownReaction((*name).to_string()))
        })
        .collect()
}

fn sort_species(species: &mut [&NuclideEntry]) {
    species.sort_by(|a, b| {
        a.z.cmp(&b.z)
            .then_with(|| a.n.cmp(&b.n))
            .then_with(|| a.isomeric_state.cmp(&b.isomeric_state))
    });
}

#[inline]
fn is_h1(e: &NuclideEntry) -> bool {
    e.z == 1 && e.n == 0
}

#[inline]
fn is_he4(e: &NuclideEntry) -> bool {
    e.z == 2 && e.n == 2
}

#[inline]
fn is_neut(e: &NuclideEntry) -> bool {
    e.z == 0 && e.n == 1
}

#[inline]
fn switch_if_necessary<'a>(
    iso1: &mut &'a NuclideEntry,
    iso2: &mut &'a NuclideEntry,
) {
    if is_h1(iso2) || (is_he4(iso2) && !is_h1(iso1)) {
        std::mem::swap(iso1, iso2);
    }
}

#[inline]
fn one_one(in1: &NuclideEntry, out1: &NuclideEntry) -> Option<&'static str> {
    if out1.z + 1 == in1.z && out1.n == in1.n + 1 {
        Some("wk")
    } else if out1.z == in1.z + 1 && out1.n + 1 == in1.n {
        Some("wk-minus")
    } else {
        None
    }
}

#[inline]
fn one_two(
    in1: &NuclideEntry,
    out1: &NuclideEntry,
    out2: &NuclideEntry,
) -> Option<&'static str> {
    if out1.chem_id == out2.chem_id {
        return None;
    }
    if is_neut(out1) && out2.z == in1.z && out2.n + 1 == in1.n {
        Some("gn")
    } else if is_h1(out1) && out2.z + 1 == in1.z && out2.n == in1.n {
        Some("gp")
    } else if is_he4(out1) && out2.z + 2 == in1.z && out2.n + 2 == in1.n {
        Some("ga")
    } else if is_h1(out1) && out2.z + 2 == in1.z && out2.n == in1.n + 1 {
        Some("wk_h1")
    } else if is_he4(out1) && out2.z + 3 == in1.z && out2.n + 1 == in1.n {
        Some("wk_he4")
    } else {
        None
    }
}

#[inline]
fn two_one(
    in1: &NuclideEntry,
    in2: &NuclideEntry,
    out1: &NuclideEntry,
) -> Option<&'static str> {
    if in1.chem_id == in2.chem_id {
        return None;
    }
    if is_neut(in1) && out1.z == in2.z && out1.n == in2.n + 1 {
        Some("ng")
    } else if is_h1(in1) && out1.z == in2.z + 1 && out1.n == in2.n {
        Some("pg")
    } else if is_he4(in1) && out1.z == in2.z + 2 && out1.n == in2.n + 2 {
        Some("ag")
    } else {
        None
    }
}

#[inline]
fn two_two(
    in1: &NuclideEntry,
    in2: &NuclideEntry,
    out1: &NuclideEntry,
    out2: &NuclideEntry,
) -> Option<&'static str> {
    // Special case `r_li7_pa_he4` precedes `in1 == in2 || out1 == out2`
    // (`rates/private/reaclib_support.f90:655-666`).
    if is_h1(in1) && in2.z == 3 && in2.n == 4 && is_he4(out1) && is_he4(out2) {
        return Some("pa");
    }
    if in1.chem_id == in2.chem_id || out1.chem_id == out2.chem_id {
        return None;
    }
    if is_he4(in1) && is_h1(out1) && out2.z == in2.z + 1 && out2.n == in2.n + 2
    {
        Some("ap")
    } else if is_h1(in1)
        && is_he4(out1)
        && out2.z + 1 == in2.z
        && out2.n + 2 == in2.n
    {
        Some("pa")
    } else if is_he4(in1)
        && is_neut(out1)
        && out2.z == in2.z + 2
        && out2.n == in2.n + 1
    {
        Some("an")
    } else if is_neut(in1)
        && is_he4(out1)
        && out2.z + 2 == in2.z
        && out2.n + 1 == in2.n
    {
        Some("na")
    } else if is_h1(in1)
        && is_neut(out1)
        && out2.z == in2.z + 1
        && out2.n + 1 == in2.n
    {
        Some("pn")
    } else if is_neut(in1)
        && is_h1(out1)
        && out2.z + 1 == in2.z
        && out2.n == in2.n + 1
    {
        Some("np")
    } else {
        None
    }
}

#[inline]
fn long_form(
    in_side: &[&NuclideEntry],
    out_side: &[&NuclideEntry],
    ec_flag: bool,
    wk_flag: bool,
) -> String {
    let op = if wk_flag {
        "wk"
    } else if ec_flag {
        "ec"
    } else {
        "to"
    };
    let in_names: Vec<&str> = in_side.iter().map(|e| e.name.trim()).collect();
    let out_names: Vec<&str> = out_side.iter().map(|e| e.name.trim()).collect();
    format!("r_{}_{op}_{}", in_names.join("_"), out_names.join("_"))
}

/// Builds a canonical MESA REACLIB reaction handle matching
/// `get1_reaction_handle` (`rates/private/reaclib_support.f90:411-763`).
pub fn get1_reaction_handle(
    ins: &[&str],
    outs: &[&str],
    reverse: bool,
    reaction_flag: char,
) -> Result<String, RatesError> {
    let cat = NuclideCatalog::builtin_ref();
    let mut in_isos = lookup_isos(cat, ins)?;
    let mut out_isos = lookup_isos(cat, outs)?;
    sort_species(&mut in_isos);
    sort_species(&mut out_isos);

    let nin = in_isos.len();
    let nout = out_isos.len();
    let ec_flag = reaction_flag == 'e';
    let wk_flag = reaction_flag == 'w';

    if ec_flag {
        if reverse {
            return Ok(String::new());
        }
        if nin == 2
            && nout == 1
            && is_h1(in_isos[0])
            && is_h1(in_isos[1])
            && out_isos[0].z == 1
            && out_isos[0].n == 1
        {
            return Ok(String::from("r_h1_h1_ec_h2"));
        } else if nin == 1 && nout == 1 {
            if in_isos[0].z == 2
                && in_isos[0].n == 1
                && out_isos[0].z == 1
                && out_isos[0].n == 2
            {
                return Ok(String::from("r_he3_ec_h3"));
            }
            if in_isos[0].z == 4
                && in_isos[0].n == 3
                && out_isos[0].z == 3
                && out_isos[0].n == 4
            {
                return Ok(String::from("r_be7_wk_li7"));
            }
        }
    } else if wk_flag {
        if reverse {
            return Ok(String::new());
        }
        if nin == 2
            && nout == 1
            && is_h1(in_isos[0])
            && is_h1(in_isos[1])
            && out_isos[0].z == 1
            && out_isos[0].n == 1
        {
            return Ok(String::from("r_h1_h1_wk_h2"));
        }
    }

    let (in_side, out_side) = if reverse {
        (&out_isos[..], &in_isos[..])
    } else {
        (&in_isos[..], &out_isos[..])
    };
    let eff_nin = in_side.len();
    let eff_nout = out_side.len();

    if (eff_nin == 1 || eff_nin == 2) && (eff_nout == 1 || eff_nout == 2) {
        let mut in1 = in_side[0];
        let in2 = if eff_nin == 2 {
            let mut b = in_side[1];
            switch_if_necessary(&mut in1, &mut b);
            b
        } else {
            in1
        };
        let mut out1 = out_side[0];
        let out2 = if eff_nout == 2 {
            let mut b = out_side[1];
            switch_if_necessary(&mut out1, &mut b);
            Some(b)
        } else {
            None
        };
        let base_name = if eff_nin == 2 {
            in2.name.trim()
        } else {
            in1.name.trim()
        };

        let short_suffix = match (eff_nin, eff_nout, out2) {
            (1, 1, None) => one_one(in1, out1),
            (1, 2, Some(o2)) => one_two(in1, out1, o2),
            (2, 1, None) => two_one(in1, in2, out1),
            (2, 2, Some(o2)) => two_two(in1, in2, out1, o2),
            _ => None,
        };
        if let Some(op) = short_suffix {
            let tail = match out2 {
                Some(o2) => o2.name.trim(),
                None => out1.name.trim(),
            };
            return Ok(format!("r_{base_name}_{op}_{tail}"));
        }
    }

    Ok(long_form(in_side, out_side, ec_flag, wk_flag))
}

/// Formats a canonical MESA REACLIB reaction handle for strong reactions
/// (`reaction_flag = '-'`, `rates/private/reaclib_support.f90:371-379`).
pub(crate) fn format_reaclib_handle(
    ins: &[&str],
    outs: &[&str],
) -> Result<String, RatesError> {
    get1_reaction_handle(ins, outs, false, '-')
}

/// Evaluates a single-direction strong JINA REACLIB rate by species lists
/// (`rates/private/ratelib.f90`, `try1_reaclib_*`).
#[inline]
pub fn try1_reaclib(
    ins: &[&str],
    outs: &[&str],
    tf: &TFactors,
) -> Result<(f64, f64), RatesError> {
    let handle = format_reaclib_handle(ins, outs)?;
    let (fr, _, rr, _) = eval_reaclib_forward_handle(&handle, tf.t9, true)?;
    Ok((fr, rr))
}

/// Evaluates a JINA REACLIB rate and reverse rate by species lists with reverse
/// fallback (excluding `(1, 4)` per `rates/private/ratelib.f90:3722-3725`,
/// `jina_reaclib_*`).
#[inline]
pub fn eval_jina_reaclib(
    ins: &[&str],
    outs: &[&str],
    tf: &TFactors,
) -> Result<(f64, f64), RatesError> {
    if let Ok(pair) = try1_reaclib(ins, outs, tf) {
        return Ok(pair);
    }
    if ins.len() == 1 && outs.len() == 4 {
        return Err(RatesError::UnknownReaction(
            format_reaclib_handle(ins, outs).unwrap_or_default(),
        ));
    }
    let (rr, fr) = try1_reaclib(outs, ins, tf)?;
    Ok((fr, rr))
}

/// Evaluates a canonical strong reaction rate and reverse rate by species lists
/// (`rates/private/ratelib.f90:4108-4157`, `reaclib_rate` and
/// `reaclib_rate_for_handle`).
pub fn reaclib_rate(
    ins: &[&str],
    outs: &[&str],
    t9: f64,
) -> Result<(f64, f64), RatesError> {
    let handle = format_reaclib_handle(ins, outs)?;
    let (fr, _, rr, _) = eval_reaclib_forward_handle(&handle, t9, true)?;
    Ok((fr, rr))
}

/// Evaluates `p(p,e+nu)h2` via JINA handle `r_h1_h1_wk_h2` with fallback to
/// [`rate_pp_fxt`] (`rates/private/ratelib.f90:119-132`, `rate_pp_jina`).
#[must_use]
pub fn rate_pp_jina(tf: &TFactors) -> (f64, f64) {
    eval_reaclib_or_fallback("r_h1_h1_wk_h2", tf, rate_pp_fxt)
}

#[inline]
fn fallback_pep_fxt(tf: &TFactors) -> (f64, f64) {
    eval_analytic_rate(26, tf)
}

/// Evaluates `p(e-p,nu)h2` via JINA handle `r_h1_h1_ec_h2` with fallback to
/// `rate_pep_fxt` (`rates/private/ratelib.f90:159-171`, `rate_pep_jina`).
#[must_use]
pub fn rate_pep_jina(tf: &TFactors) -> (f64, f64) {
    eval_reaclib_or_fallback("r_h1_h1_ec_h2", tf, fallback_pep_fxt)
}

/// Evaluates `h2(p,g)he3` via JINA REACLIB
/// (`rates/private/ratelib.f90:243-249`, `rate_dpg_jina`).
pub fn rate_dpg_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["h1", "h2"], &["he3"], tf)
}

#[inline]
fn fallback_hep_fxt(tf: &TFactors) -> (f64, f64) {
    eval_analytic_rate(17, tf)
}

/// Evaluates `he3(p,e+nu)he4` via JINA handle `r_h1_he3_wk_he4` with fallback
/// to `rate_hep_fxt` (`rates/private/ratelib.f90:300-312`, `rate_hep_jina`).
#[must_use]
pub fn rate_hep_jina(tf: &TFactors) -> (f64, f64) {
    eval_reaclib_or_fallback("r_h1_he3_wk_he4", tf, fallback_hep_fxt)
}

/// Evaluates `he3(he3,2p)he4` via JINA REACLIB
/// (`rates/private/ratelib.f90:378-384`, `rate_he3he3_jina`).
pub fn rate_he3he3_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["he3", "he3"], &["h1", "h1", "he4"], tf)
}

/// Evaluates `he4(he3,g)be7` via JINA REACLIB
/// (`rates/private/ratelib.f90:390-396`, `rate_he3he4_jina`).
pub fn rate_he3he4_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["he4", "he3"], &["be7"], tf)
}

/// Evaluates `li7(p,a)he4` via JINA REACLIB
/// (`rates/private/ratelib.f90:662-667`, `rate_li7pa_jina`).
pub fn rate_li7pa_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["h1", "li7"], &["he4", "he4"], tf)
}

#[inline]
fn fallback_b8ep(tf: &TFactors) -> (f64, f64) {
    eval_analytic_rate(3, tf)
}

/// Evaluates `be7(e-,nu)li7` via JINA handle `r_be7_wk_li7` with upstream's
/// fallback to `rate_b8ep` (`rates/private/ratelib.f90:699-710`,
/// `rate_be7em_jina`).
#[must_use]
pub fn rate_be7em_jina(tf: &TFactors) -> (f64, f64) {
    eval_reaclib_or_fallback("r_be7_wk_li7", tf, fallback_b8ep)
}

/// Evaluates `be7(p,g)b8` via JINA REACLIB
/// (`rates/private/ratelib.f90:745-751`, `rate_be7pg_jina`).
pub fn rate_be7pg_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["h1", "be7"], &["b8"], tf)
}

/// Evaluates `b8(e+nu)2he4` via JINA handle `r_b8_wk_he4_he4` with fallback to
/// `rate_b8ep` (`rates/private/ratelib.f90:798-809`, `rate_b8_wk_he4_he4_jina`).
#[must_use]
pub fn rate_b8_wk_he4_he4_jina(tf: &TFactors) -> (f64, f64) {
    eval_reaclib_or_fallback("r_b8_wk_he4_he4", tf, fallback_b8ep)
}

/// Evaluates `c12(p,g)n13` via JINA REACLIB
/// (`rates/private/ratelib.f90:851-857`, `rate_c12pg_jina`).
pub fn rate_c12pg_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["h1", "c12"], &["n13"], tf)
}

/// Evaluates `c12(c12,p)na23` via JINA REACLIB
/// (`rates/private/ratelib.f90:970-976`, `rate_c12c12p_jina`).
pub fn rate_c12c12p_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["c12", "c12"], &["h1", "na23"], tf)
}

/// Evaluates `c12(c12,a)ne20` via JINA REACLIB
/// (`rates/private/ratelib.f90:1044-1050`, `rate_c12c12a_jina`).
pub fn rate_c12c12a_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["c12", "c12"], &["he4", "ne20"], tf)
}

/// Evaluates combined `c12 + o16` alpha and proton branches via JINA REACLIB
/// (`rates/private/ratelib.f90:1204-1213,1243-1257`, `rate_c12o16_jina`).
pub fn rate_c12o16_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    let (fr, rr) = eval_jina_reaclib(&["c12", "o16"], &["he4", "mg24"], tf)?;
    let (fr1, rr1) = eval_jina_reaclib(&["c12", "o16"], &["h1", "al27"], tf)?;
    Ok((fr + fr1, rr + rr1))
}

/// Evaluates `c13(p,g)n14` via JINA REACLIB
/// (`rates/private/ratelib.f90:1372-1378`, `rate_c13pg_jina`).
pub fn rate_c13pg_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["h1", "c13"], &["n14"], tf)
}

/// Evaluates `c13(a,n)o16` via JINA REACLIB
/// (`rates/private/ratelib.f90:1381-1387`, `rate_c13an_jina`).
pub fn rate_c13an_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["he4", "c13"], &["neut", "o16"], tf)
}

/// Evaluates `n13(p,g)o14` via JINA REACLIB
/// (`rates/private/ratelib.f90:1448-1454`, `rate_n13pg_jina`).
pub fn rate_n13pg_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["h1", "n13"], &["o14"], tf)
}

/// Evaluates `n13(a,p)o16` via JINA REACLIB
/// (`rates/private/ratelib.f90:1458-1464`, `rate_n13ap_jina`).
pub fn rate_n13ap_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["he4", "n13"], &["h1", "o16"], tf)
}

/// Evaluates `n14(p,g)o15` via JINA REACLIB
/// (`rates/private/ratelib.f90:1471-1477`, `rate_n14pg_jina`).
pub fn rate_n14pg_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["h1", "n14"], &["o15"], tf)
}

/// Evaluates `o14(a,p)f17` via JINA REACLIB
/// (`rates/private/ratelib.f90:1600-1606`, `rate_o14ap_jina`).
pub fn rate_o14ap_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["he4", "o14"], &["h1", "f17"], tf)
}

/// Evaluates `o14(a,g)ne18` via JINA REACLIB
/// (`rates/private/ratelib.f90:1610-1616`, `rate_o14ag_jina`).
pub fn rate_o14ag_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["he4", "o14"], &["ne18"], tf)
}

/// Evaluates `o15(a,g)ne19` via JINA REACLIB
/// (`rates/private/ratelib.f90:1657-1663`, `rate_o15ag_jina`).
pub fn rate_o15ag_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["he4", "o15"], &["ne19"], tf)
}

/// Evaluates `o16(p,g)f17` via JINA REACLIB
/// (`rates/private/ratelib.f90:1692-1698`, `rate_o16pg_jina`).
pub fn rate_o16pg_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["h1", "o16"], &["f17"], tf)
}

/// Evaluates `o16(a,g)ne20` via JINA REACLIB
/// (`rates/private/ratelib.f90:1734-1740`, `rate_o16ag_jina`).
pub fn rate_o16ag_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["he4", "o16"], &["ne20"], tf)
}

/// Evaluates `o17(p,a)n14` via JINA REACLIB
/// (`rates/private/ratelib.f90:1944-1950`, `rate_o17pa_jina`).
pub fn rate_o17pa_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["h1", "o17"], &["he4", "n14"], tf)
}

/// Evaluates `o18(p,a)n15` via JINA REACLIB
/// (`rates/private/ratelib.f90:2000-2006`, `rate_o18pa_jina`).
pub fn rate_o18pa_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["h1", "o18"], &["he4", "n15"], tf)
}

/// Evaluates `o18(p,g)f19` via JINA REACLIB
/// (`rates/private/ratelib.f90:2011-2017`, `rate_o18pg_jina`).
pub fn rate_o18pg_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["h1", "o18"], &["f19"], tf)
}

/// Evaluates `o18(a,g)ne22` via JINA REACLIB
/// (`rates/private/ratelib.f90:2022-2028`, `rate_o18ag_jina`).
pub fn rate_o18ag_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["he4", "o18"], &["ne22"], tf)
}

/// Evaluates `f17(a,p)ne20` via JINA REACLIB
/// (`rates/private/ratelib.f90:2043-2049`, `rate_f17ap_jina`).
pub fn rate_f17ap_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["he4", "f17"], &["h1", "ne20"], tf)
}

/// Evaluates `f18(p,a)o15` via JINA REACLIB
/// (`rates/private/ratelib.f90:2076-2082`, `rate_f18pa_jina`).
pub fn rate_f18pa_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["h1", "f18"], &["he4", "o15"], tf)
}

/// Evaluates `f19(p,a)o16` via JINA REACLIB
/// (`rates/private/ratelib.f90:2135-2140`, `rate_f19pa_jina`).
pub fn rate_f19pa_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["h1", "f19"], &["he4", "o16"], tf)
}

/// Evaluates `f19(a,p)ne22` via JINA REACLIB
/// (`rates/private/ratelib.f90:2162-2168`, `rate_f19ap_jina`).
pub fn rate_f19ap_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["he4", "f19"], &["h1", "ne22"], tf)
}

/// Evaluates `ne20(p,g)na21` via JINA REACLIB
/// (`rates/private/ratelib.f90:2314-2320`, `rate_ne20pg_jina`).
pub fn rate_ne20pg_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["h1", "ne20"], &["na21"], tf)
}

/// Evaluates `ne20(a,g)mg24` via JINA REACLIB
/// (`rates/private/ratelib.f90:2335-2341`, `rate_ne20ag_jina`).
pub fn rate_ne20ag_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["he4", "ne20"], &["mg24"], tf)
}

/// Evaluates `ne22(p,g)na23` via JINA REACLIB
/// (`rates/private/ratelib.f90:2352-2358`, `rate_ne22pg_jina`).
pub fn rate_ne22pg_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["h1", "ne22"], &["na23"], tf)
}

/// Evaluates `ne22(a,g)mg26` via JINA REACLIB
/// (`rates/private/ratelib.f90:2362-2368`, `rate_ne22ag_jina`).
pub fn rate_ne22ag_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["he4", "ne22"], &["mg26"], tf)
}

/// Evaluates `mg24(a,g)si28` via JINA REACLIB
/// (`rates/private/ratelib.f90:2418-2424`, `rate_mg24ag_jina`).
pub fn rate_mg24ag_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["he4", "mg24"], &["si28"], tf)
}

/// Evaluates `si28(a,g)s32` via JINA REACLIB
/// (`rates/private/ratelib.f90:2511-2521`, `rate_si28ag_jina`).
pub fn rate_si28ag_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["he4", "si28"], &["s32"], tf)
}

/// Evaluates `s32(a,g)ar36` via JINA REACLIB
/// (`rates/private/ratelib.f90:2632-2638`, `rate_s32ag_jina`).
pub fn rate_s32ag_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["he4", "s32"], &["ar36"], tf)
}

/// Evaluates `ar36(a,g)ca40` via JINA REACLIB
/// (`rates/private/ratelib.f90:2738-2744`, `rate_ar36ag_jina`).
pub fn rate_ar36ag_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["he4", "ar36"], &["ca40"], tf)
}

/// Evaluates `ca40(a,g)ti44` via JINA REACLIB
/// (`rates/private/ratelib.f90:2845-2852`, `rate_ca40ag_jina`).
pub fn rate_ca40ag_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["he4", "ca40"], &["ti44"], tf)
}

/// Evaluates `ti44(a,g)cr48` via JINA REACLIB
/// (`rates/private/ratelib.f90:2960-2966`, `rate_ti44ag_jina`).
pub fn rate_ti44ag_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["he4", "ti44"], &["cr48"], tf)
}

/// Evaluates `cr48(a,g)fe52` via JINA REACLIB
/// (`rates/private/ratelib.f90:3072-3078`, `rate_cr48ag_jina`).
pub fn rate_cr48ag_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["he4", "cr48"], &["fe52"], tf)
}

/// Evaluates `v44(p,g)cr45` via JINA REACLIB
/// (`rates/private/ratelib.f90:3385-3391`, `rate_v44pg_jina`).
pub fn rate_v44pg_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["h1", "v44"], &["cr45"], tf)
}

/// Evaluates `v45(p,g)cr46` via JINA REACLIB
/// (`rates/private/ratelib.f90:3394-3400`, `rate_v45pg_jina`).
pub fn rate_v45pg_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["h1", "v45"], &["cr46"], tf)
}

/// Evaluates `co53(p,g)ni54` via JINA REACLIB
/// (`rates/private/ratelib.f90:3402-3408`, `rate_co53pg_jina`).
pub fn rate_co53pg_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["h1", "co53"], &["ni54"], tf)
}

/// Evaluates `co54(p,g)ni55` via JINA REACLIB
/// (`rates/private/ratelib.f90:3411-3417`, `rate_co54pg_jina`).
pub fn rate_co54pg_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["h1", "co54"], &["ni55"], tf)
}

/// Evaluates `ga62(p,g)ge63` via JINA REACLIB
/// (`rates/private/ratelib.f90:3419-3425`, `rate_ga62pg_jina`).
pub fn rate_ga62pg_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["h1", "ga62"], &["ge63"], tf)
}

/// Evaluates `ga63(p,g)ge64` via JINA REACLIB
/// (`rates/private/ratelib.f90:3428-3434`, `rate_ga63pg_jina`).
pub fn rate_ga63pg_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["h1", "ga63"], &["ge64"], tf)
}

/// Evaluates `fe52(a,g)ni56` via JINA REACLIB
/// (`rates/private/ratelib.f90:3438-3443`, `rate_fe52ag_jina`).
pub fn rate_fe52ag_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["he4", "fe52"], &["ni56"], tf)
}

/// Evaluates `fe54(a,g)ni58` via JINA REACLIB
/// (`rates/private/ratelib.f90:3446-3451`, `rate_fe54ag_jina`).
pub fn rate_fe54ag_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["he4", "fe54"], &["ni58"], tf)
}

/// Evaluates `fe56(p,g)co57` via JINA REACLIB
/// (`rates/private/ratelib.f90:3486-3491`, `rate_fe56pg_jina`).
pub fn rate_fe56pg_jina(tf: &TFactors) -> Result<(f64, f64), RatesError> {
    eval_jina_reaclib(&["h1", "fe56"], &["co57"], tf)
}
