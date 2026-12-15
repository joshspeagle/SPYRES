// SPDX-License-Identifier: GPL-3.0-or-later
//! Line-oriented Fortran list-directed lexer and `get-input` pruner.

use crate::error::AdiplsError;

/// Values of one list-directed `read(unit,*)` of `nitems` items: starting at
/// the next record, items are taken across records until all have a value
/// (a null item, or a missing item at the end of a record, leaves the
/// variable unchanged only when given as a comma); the remainder of the last
/// record is skipped. Returns the line of the first record.
pub(super) fn read_list_items(
    lines: &[(usize, &str)],
    cursor: &mut usize,
    nitems: usize,
    kind: &'static str,
) -> Result<(usize, Vec<Option<String>>), AdiplsError> {
    let mut items = Vec::with_capacity(nitems);
    let mut first = None;
    while items.len() < nitems {
        let (ln, raw) =
            next_line(lines, cursor, kind, "list-directed input record")?;
        first.get_or_insert(ln);
        items.extend(parse_fortran_record(raw, kind, ln)?);
    }
    items.truncate(nitems);
    Ok((first.unwrap_or(0), items))
}

pub(super) fn next_line<'a>(
    lines: &[(usize, &'a str)],
    cursor: &mut usize,
    kind: &'static str,
    expected: &str,
) -> Result<(usize, &'a str), AdiplsError> {
    if *cursor >= lines.len() {
        return Err(AdiplsError::Parse {
            kind,
            line: lines.last().map_or(0, |&(ln, _)| ln),
            message: format!("unexpected EOF waiting for {expected}"),
        });
    }
    let item = lines[*cursor];
    *cursor += 1;
    Ok(item)
}

/// Parse one Fortran list-directed input record into slots (`None` for comma
/// null items, `Some(val)` for tokens/strings). Supports repeat counts `k*val`
/// and `k*`.
pub(super) fn parse_fortran_record(
    line: &str,
    kind: &'static str,
    lineno: usize,
) -> Result<Vec<Option<String>>, AdiplsError> {
    let bytes = line.as_bytes();
    let len = bytes.len();
    let mut i = skip_hws(bytes, 0);
    let mut slots = Vec::new();

    while i < len {
        if bytes[i] == b'/' {
            break;
        }
        if bytes[i] == b',' {
            slots.push(None);
            i = skip_hws(bytes, i + 1);
            continue;
        }

        if bytes[i] == b'\'' || bytes[i] == b'"' {
            let quote = bytes[i];
            i += 1;
            let mut val = String::new();
            let mut closed = false;
            while i < len {
                if bytes[i] == quote {
                    if i + 1 < len && bytes[i + 1] == quote {
                        val.push(char::from(quote));
                        i += 2;
                    } else {
                        i += 1;
                        closed = true;
                        break;
                    }
                } else {
                    val.push(char::from(bytes[i]));
                    i += 1;
                }
            }
            if !closed {
                return Err(AdiplsError::Parse {
                    kind,
                    line: lineno,
                    message: String::from(
                        "unterminated quoted string in Fortran record",
                    ),
                });
            }
            slots.push(Some(val));
        } else {
            let start = i;
            while i < len
                && !is_hws(bytes[i])
                && bytes[i] != b','
                && bytes[i] != b'/'
            {
                i += 1;
            }
            let raw = &line[start..i];
            if let Some((cnt_str, rest)) = raw.split_once('*') {
                let count = cnt_str.parse::<usize>().map_err(|_| {
                    AdiplsError::Parse {
                        kind,
                        line: lineno,
                        message: format!(
                            "invalid repeat factor '{cnt_str}' in '{raw}'"
                        ),
                    }
                })?;
                if count == 0 {
                    return Err(AdiplsError::Parse {
                        kind,
                        line: lineno,
                        message: format!("zero repeat factor in '{raw}'"),
                    });
                }
                let item = if rest.is_empty() {
                    None
                } else {
                    Some(rest.to_owned())
                };
                for _ in 0..count {
                    slots.push(item.clone());
                }
            } else {
                slots.push(Some(raw.to_owned()));
            }
        }

        i = skip_hws(bytes, i);
        if i < len && bytes[i] == b',' {
            i = skip_hws(bytes, i + 1);
        }
    }

    Ok(slots)
}

const fn is_hws(b: u8) -> bool {
    b == b' ' || b == b'\t'
}

fn skip_hws(bytes: &[u8], mut idx: usize) -> usize {
    while idx < bytes.len() && is_hws(bytes[idx]) {
        idx += 1;
    }
    idx
}

pub(super) fn check_no_extra_values(
    slots: &[Option<String>],
    max_vars: usize,
    kind: &'static str,
    lineno: usize,
) -> Result<(), AdiplsError> {
    if let Some(extra) = slots.iter().skip(max_vars).flatten().next() {
        return Err(AdiplsError::Parse {
            kind,
            line: lineno,
            message: format!(
                "unexpected extra value '{extra}' past {max_vars} fields"
            ),
        });
    }
    Ok(())
}

pub(super) fn apply_i32(
    slots: &[Option<String>],
    idx: usize,
    target: &mut i32,
    kind: &'static str,
    lineno: usize,
) -> Result<(), AdiplsError> {
    if let Some(Some(tok)) = slots.get(idx) {
        *target = parse_i32_token(tok, kind, lineno)?;
    }
    Ok(())
}

pub(super) fn apply_f64(
    slots: &[Option<String>],
    idx: usize,
    target: &mut f64,
    kind: &'static str,
    lineno: usize,
) -> Result<(), AdiplsError> {
    if let Some(Some(tok)) = slots.get(idx) {
        *target = parse_f64_token(tok, kind, lineno)?;
    }
    Ok(())
}

pub(super) fn parse_i32_token(
    tok: &str,
    kind: &'static str,
    lineno: usize,
) -> Result<i32, AdiplsError> {
    tok.trim().parse::<i32>().map_err(|_| AdiplsError::Parse {
        kind,
        line: lineno,
        message: format!("invalid integer token '{tok}'"),
    })
}

pub(super) fn parse_f64_token(
    tok: &str,
    kind: &'static str,
    lineno: usize,
) -> Result<f64, AdiplsError> {
    let trimmed = tok.trim();
    let normalized = if trimmed.contains(['d', 'D']) {
        trimmed.replace(['d', 'D'], "e")
    } else {
        trimmed.to_owned()
    };
    let val = normalized.parse::<f64>().map_err(|_| AdiplsError::Parse {
        kind,
        line: lineno,
        message: format!("invalid float token '{tok}'"),
    })?;
    if !val.is_finite() {
        return Err(AdiplsError::Parse {
            kind,
            line: lineno,
            message: format!("non-finite float token '{tok}'"),
        });
    }
    Ok(val)
}

/// Filter a raw `adipls.c.in` control deck with the exact MESA `get-input`
/// rule (`adipls/adipack.c/bin/get-input`: `grep -E '# *$|@ *$' | sed -e
/// 's/ *[#,@] *$//'`).
#[must_use]
pub fn prune_adipls_c_in(raw: &str) -> String {
    let mut out = String::new();
    for line in raw.lines() {
        let trimmed_spaces = line.trim_end_matches(' ');
        if let Some(stripped) = trimmed_spaces
            .strip_suffix('#')
            .or_else(|| trimmed_spaces.strip_suffix('@'))
        {
            out.push_str(stripped.trim_end_matches(' '));
            out.push('\n');
        }
    }
    out
}
