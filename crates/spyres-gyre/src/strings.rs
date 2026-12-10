// SPDX-License-Identifier: GPL-3.0-only
//! GYRE `string_m` routines that the MESA path reaches
//! (`common/string_m.fypp`). The `parse_value(s)`, `join_fmts`, `sprint`,
//! `subst` and `rjust` routines are used only by GYRE's output writers and
//! are declared not applicable.

/// `split_list(list, delim, unique)` (`common/string_m.fypp:65-133`): the
/// elements of the delimited list, each left-adjusted. Fortran pads every
/// element to `LEN(list)` blanks, so trailing blanks are dropped here; the
/// comparisons that use the result ignore them. A list that is blank (or
/// blank after the last delimiter) ends the loop, so a trailing delimiter
/// adds no empty element. With `unique`, `elems(unique_indices(elems))`
/// keeps one of each distinct element, in increasing character order.
#[must_use]
pub fn split_list(list: &str, delim: char, unique: bool) -> Vec<String> {
    let mut elems: Vec<String> = Vec::new();
    let mut list_ = list;
    loop {
        if list_.trim_end_matches(' ').is_empty() {
            break;
        }
        match list_.find(delim) {
            None => {
                elems.push(adjustl(list_).to_string());
                break;
            }
            Some(j) => {
                elems.push(adjustl(&list_[..j]).to_string());
                list_ = &list_[j + delim.len_utf8()..];
            }
        }
    }
    if unique {
        elems.sort();
        elems.dedup();
    }
    elems
}

/// `ADJUSTL(a)` without the blank padding: leading blanks removed and
/// trailing blanks dropped.
fn adjustl(a: &str) -> &str {
    a.trim_start_matches(' ').trim_end_matches(' ')
}
