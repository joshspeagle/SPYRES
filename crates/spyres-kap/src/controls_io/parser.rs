// SPDX-License-Identifier: GPL-3.0-or-later
//! Low-level Fortran `&kap` namelist tokenizer and typed assignment helpers.

use crate::types::KapError;

use super::namelist::KapNamelist;

pub(super) fn extract_kap_namelist_body(text: &str) -> Option<String> {
    let mut in_kap = false;
    let mut in_quote: Option<char> = None;
    let mut out = String::new();
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0_usize;
    while i < chars.len() {
        let ch = chars[i];
        if let Some(q) = in_quote {
            if in_kap {
                out.push(ch);
            }
            if ch == q {
                in_quote = None;
            }
            i += 1;
            continue;
        }
        if ch == '!' {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            if in_kap {
                out.push('\n');
            }
            continue;
        }
        if ch == '\'' || ch == '"' {
            in_quote = Some(ch);
            if in_kap {
                out.push(ch);
            }
            i += 1;
            continue;
        }
        if !in_kap && ch == '&' {
            let rest: String = chars[i + 1..].iter().take(3).collect();
            let next_ok = chars
                .get(i + 4)
                .is_none_or(|c| c.is_whitespace() || *c == '!' || *c == '/');
            if rest.eq_ignore_ascii_case("kap") && next_ok {
                in_kap = true;
                i += 4;
                continue;
            }
        } else if in_kap && ch == '/' {
            return Some(out);
        }
        if in_kap {
            out.push(ch);
        }
        i += 1;
    }
    None
}

fn split_top_level_entries(body: &str) -> Vec<String> {
    let mut entries = Vec::new();
    let mut cur = String::new();
    let mut in_quote: Option<char> = None;
    let mut paren_depth = 0_usize;
    for ch in body.chars() {
        if let Some(q) = in_quote {
            cur.push(ch);
            if ch == q {
                in_quote = None;
            }
            continue;
        }
        match ch {
            '\'' | '"' => {
                in_quote = Some(ch);
                cur.push(ch);
            }
            '(' => {
                paren_depth += 1;
                cur.push(ch);
            }
            ')' => {
                paren_depth = paren_depth.saturating_sub(1);
                cur.push(ch);
            }
            ',' | '\n' | '\r' if paren_depth == 0 => {
                let t = cur.trim();
                if !t.is_empty() {
                    entries.push(t.to_string());
                }
                cur.clear();
            }
            _ => cur.push(ch),
        }
    }
    let t = cur.trim();
    if !t.is_empty() {
        entries.push(t.to_string());
    }
    entries
}

fn parse_fortran_f64(raw: &str) -> Result<f64, KapError> {
    let norm = raw.trim().replace(['d', 'D'], "e");
    norm.parse::<f64>().map_err(|_| {
        KapError::InvalidOption(format!("invalid real literal '{raw}'"))
    })
}

fn parse_fortran_usize(raw: &str) -> Result<usize, KapError> {
    raw.trim().parse::<usize>().map_err(|_| {
        KapError::InvalidOption(format!("invalid usize literal '{raw}'"))
    })
}

fn parse_fortran_i64(raw: &str) -> Result<i64, KapError> {
    raw.trim().parse::<i64>().map_err(|_| {
        KapError::InvalidOption(format!("invalid integer literal '{raw}'"))
    })
}

fn parse_fortran_bool(raw: &str) -> Result<bool, KapError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        ".true." | "true" | "t" | ".t." => Ok(true),
        ".false." | "false" | "f" | ".f." => Ok(false),
        _ => Err(KapError::InvalidOption(format!(
            "invalid logical literal '{raw}'"
        ))),
    }
}

fn parse_fortran_str(raw: &str) -> String {
    let t = raw.trim();
    if (t.starts_with('\'') && t.ends_with('\''))
        || (t.starts_with('"') && t.ends_with('"'))
    {
        t[1..t.len().saturating_sub(1)].to_string()
    } else {
        t.to_string()
    }
}

fn parse_lhs_index(lhs: &str) -> (String, Option<usize>, bool) {
    let l = lhs.trim().to_ascii_lowercase();
    if let Some((base, rest)) = l.split_once('(') {
        if let Some(idx_str) = rest.strip_suffix(')') {
            let idx_str = idx_str.trim();
            if let Ok(idx) = idx_str.parse::<usize>() {
                return (base.trim().to_string(), Some(idx), false);
            }
            if idx_str == ":" {
                return (base.trim().to_string(), None, true);
            }
        }
    }
    (l, None, false)
}

pub(super) fn apply_namelist_body(
    nml: &mut KapNamelist,
    body: &str,
) -> Result<(), KapError> {
    // Recombine continuation tokens when array values span commas: e.g. `k(:) = 1, 2`
    let raw_items = split_top_level_entries(body);
    let mut assignments: Vec<(String, String)> = Vec::new();
    for item in raw_items {
        if let Some((lhs, rhs)) = item.split_once('=') {
            assignments.push((lhs.trim().to_string(), rhs.trim().to_string()));
        } else if let Some((_, prev_rhs)) = assignments.last_mut() {
            prev_rhs.push(',');
            prev_rhs.push_str(item.trim());
        } else {
            return Err(KapError::InvalidOption(format!(
                "invalid &kap namelist entry '{item}'"
            )));
        }
    }

    for (lhs_raw, rhs_raw) in assignments {
        let (key, idx_opt, is_slice) = parse_lhs_index(&lhs_raw);
        match key.as_str() {
            "zbase" => nml.zbase = parse_fortran_f64(&rhs_raw)?,
            "kap_file_prefix" => {
                nml.kap_file_prefix = parse_fortran_str(&rhs_raw);
            }
            "kap_co_prefix" => {
                nml.kap_co_prefix = parse_fortran_str(&rhs_raw);
            }
            "kap_lowt_prefix" => {
                nml.kap_low_t_prefix = parse_fortran_str(&rhs_raw);
            }
            "aesopus_filename" => {
                nml.aesopus_filename = parse_fortran_str(&rhs_raw);
            }
            "user_num_kap_xs" => {
                nml.user_num_kap_xs = parse_fortran_usize(&rhs_raw)?;
            }
            "user_num_kap_zs" => {
                nml.user_num_kap_zs = parse_fortran_usize(&rhs_raw)?;
            }
            "user_num_kap_co_xs" => {
                nml.user_num_kap_co_xs = parse_fortran_usize(&rhs_raw)?;
            }
            "user_num_kap_co_zs" => {
                nml.user_num_kap_co_zs = parse_fortran_usize(&rhs_raw)?;
            }
            "user_num_kap_lowt_xs" => {
                nml.user_num_kap_low_t_xs = parse_fortran_usize(&rhs_raw)?;
            }
            "user_num_kap_lowt_zs" => {
                nml.user_num_kap_low_t_zs = parse_fortran_usize(&rhs_raw)?;
            }
            "kap_blend_logt_upper_bdy" => {
                nml.kap_blend_log_t_upper_bdy = parse_fortran_f64(&rhs_raw)?;
            }
            "kap_blend_logt_lower_bdy" => {
                nml.kap_blend_log_t_lower_bdy = parse_fortran_f64(&rhs_raw)?;
            }
            "cubic_interpolation_in_x" => {
                nml.cubic_interpolation_in_x = parse_fortran_bool(&rhs_raw)?;
            }
            "cubic_interpolation_in_z" => {
                nml.cubic_interpolation_in_z = parse_fortran_bool(&rhs_raw)?;
            }
            "include_electron_conduction" => {
                nml.include_electron_conduction = parse_fortran_bool(&rhs_raw)?;
            }
            "use_blouin_conductive_opacities" => {
                nml.use_blouin_conductive_opacities =
                    parse_fortran_bool(&rhs_raw)?;
            }
            "use_zbase_for_type1" => {
                nml.use_zbase_for_type1 = parse_fortran_bool(&rhs_raw)?;
            }
            "use_type2_opacities" => {
                nml.use_type2_opacities = parse_fortran_bool(&rhs_raw)?;
            }
            "kap_type2_full_off_x" => {
                nml.kap_type2_full_off_x = parse_fortran_f64(&rhs_raw)?;
            }
            "kap_type2_full_on_x" => {
                nml.kap_type2_full_on_x = parse_fortran_f64(&rhs_raw)?;
            }
            "kap_type2_full_off_dz" => {
                nml.kap_type2_full_off_dz = parse_fortran_f64(&rhs_raw)?;
            }
            "kap_type2_full_on_dz" => {
                nml.kap_type2_full_on_dz = parse_fortran_f64(&rhs_raw)?;
            }
            "show_info" => nml.show_info = parse_fortran_bool(&rhs_raw)?,
            "use_other_elect_cond_opacity" => {
                nml.use_other_elect_cond_opacity =
                    parse_fortran_bool(&rhs_raw)?;
            }
            "use_other_compton_opacity" => {
                nml.use_other_compton_opacity = parse_fortran_bool(&rhs_raw)?;
            }
            "use_other_radiative_opacity" => {
                nml.use_other_radiative_opacity = parse_fortran_bool(&rhs_raw)?;
            }
            "read_extra_kap_inlist" => {
                assign_array(
                    &mut nml.read_extra_kap_inlist,
                    idx_opt,
                    is_slice,
                    &rhs_raw,
                    parse_fortran_bool,
                )?;
            }
            "extra_kap_inlist_name" => {
                assign_array(
                    &mut nml.extra_kap_inlist_name,
                    idx_opt,
                    is_slice,
                    &rhs_raw,
                    |s| Ok(parse_fortran_str(s)),
                )?;
            }
            "kap_ctrl" => assign_array(
                &mut nml.kap_ctrl,
                idx_opt,
                is_slice,
                &rhs_raw,
                parse_fortran_f64,
            )?,
            "kap_integer_ctrl" => assign_array(
                &mut nml.kap_integer_ctrl,
                idx_opt,
                is_slice,
                &rhs_raw,
                parse_fortran_i64,
            )?,
            "kap_logical_ctrl" => assign_array(
                &mut nml.kap_logical_ctrl,
                idx_opt,
                is_slice,
                &rhs_raw,
                parse_fortran_bool,
            )?,
            "kap_character_ctrl" => assign_array(
                &mut nml.kap_character_ctrl,
                idx_opt,
                is_slice,
                &rhs_raw,
                |s| Ok(parse_fortran_str(s)),
            )?,
            "user_kap_xs" => assign_array(
                &mut nml.user_kap_xs,
                idx_opt,
                is_slice,
                &rhs_raw,
                parse_fortran_f64,
            )?,
            "user_kap_zs" => assign_array(
                &mut nml.user_kap_zs,
                idx_opt,
                is_slice,
                &rhs_raw,
                parse_fortran_f64,
            )?,
            "user_num_kap_xs_for_this_z" => assign_array(
                &mut nml.user_num_kap_xs_for_this_z,
                idx_opt,
                is_slice,
                &rhs_raw,
                parse_fortran_usize,
            )?,
            "user_kap_co_xs" => assign_array(
                &mut nml.user_kap_co_xs,
                idx_opt,
                is_slice,
                &rhs_raw,
                parse_fortran_f64,
            )?,
            "user_kap_co_zs" => assign_array(
                &mut nml.user_kap_co_zs,
                idx_opt,
                is_slice,
                &rhs_raw,
                parse_fortran_f64,
            )?,
            "user_num_kap_co_xs_for_this_z" => assign_array(
                &mut nml.user_num_kap_co_xs_for_this_z,
                idx_opt,
                is_slice,
                &rhs_raw,
                parse_fortran_usize,
            )?,
            "user_kap_lowt_xs" => assign_array(
                &mut nml.user_kap_low_t_xs,
                idx_opt,
                is_slice,
                &rhs_raw,
                parse_fortran_f64,
            )?,
            "user_kap_lowt_zs" => assign_array(
                &mut nml.user_kap_low_t_zs,
                idx_opt,
                is_slice,
                &rhs_raw,
                parse_fortran_f64,
            )?,
            "user_num_kap_lowt_xs_for_this_z" => assign_array(
                &mut nml.user_num_kap_low_t_xs_for_this_z,
                idx_opt,
                is_slice,
                &rhs_raw,
                parse_fortran_usize,
            )?,
            _ => {
                return Err(KapError::InvalidOption(format!(
                    "unknown &kap namelist variable '{lhs_raw}'"
                )));
            }
        }
    }
    Ok(())
}

fn assign_array<T: Clone, F: Fn(&str) -> Result<T, KapError>>(
    arr: &mut [T],
    idx_opt: Option<usize>,
    is_slice: bool,
    rhs: &str,
    parse: F,
) -> Result<(), KapError> {
    let vals: Vec<&str> = rhs.split(',').collect();
    let len = arr.len();
    if let Some(one_based) = idx_opt {
        let start = one_based.checked_sub(1).ok_or_else(|| {
            KapError::InvalidOption(format!(
                "0 index out of 1-based array bounds (1..={len})"
            ))
        })?;
        for (off, raw) in vals.into_iter().enumerate() {
            let slot = arr.get_mut(start + off).ok_or_else(|| {
                KapError::InvalidOption(format!(
                    "index {} exceeds array length {len}",
                    start + off + 1
                ))
            })?;
            *slot = parse(raw)?;
        }
    } else if is_slice && vals.len() == 1 {
        let v = parse(vals[0])?;
        for slot in arr.iter_mut() {
            *slot = v.clone();
        }
    } else {
        for (off, raw) in vals.into_iter().enumerate() {
            let slot = arr.get_mut(off).ok_or_else(|| {
                KapError::InvalidOption(format!(
                    "index {} exceeds array length {len}",
                    off + 1
                ))
            })?;
            *slot = parse(raw)?;
        }
    }
    Ok(())
}
