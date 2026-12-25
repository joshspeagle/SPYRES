// SPDX-License-Identifier: GPL-3.0-or-later
//! Contract tests for the generic `b%` field accessor (`#1832`, `#2245`)
//! against the migration-map fragment `benchmarks/migration_map/fields.toml`,
//! the declared public contract of every MESA `26.4.1` `binary_info` field
//! name: a row marked readable must return a value, and every other row must
//! return the explicit `Unavailable` error carrying the fragment's status.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::PathBuf;

use crate::common;
use spyres_binary::{binary_field_catalog, binary_get_field, FieldLookupError};
use spyres_star::StarFieldValue;

/// `mesa_name`, `status`, `transform` and `issues` of one `[[rows]]` entry.
struct MapRow {
    mesa_name: String,
    status: String,
    transform: String,
    issues: Vec<String>,
}

/// Value of a `key = "text"` line (the fragment writes no escapes in these
/// keys; the row-count check below fails if a row is missed).
fn quoted(line: &str, key: &str) -> Option<String> {
    let rest = line.strip_prefix(key)?.trim_start().strip_prefix('=')?;
    let rest = rest.trim();
    let inner = rest.strip_prefix('"')?.strip_suffix('"')?;
    Some(inner.to_string())
}

fn load_map_rows() -> Vec<MapRow> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/migration_map/fields.toml");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let mut rows = Vec::new();
    for block in text.split("[[rows]]").skip(1) {
        let mut name = None;
        let mut status = None;
        let mut transform = None;
        let mut issues = None;
        for line in block.lines().map(str::trim) {
            if let Some(v) = quoted(line, "mesa_name") {
                name = Some(v);
            } else if let Some(v) = quoted(line, "status") {
                status = Some(v);
            } else if let Some(v) = quoted(line, "transform") {
                transform = Some(v);
            } else if let Some(rest) = line.strip_prefix("issues") {
                let list = rest
                    .trim_start()
                    .strip_prefix('=')
                    .map(str::trim)
                    .and_then(|r| r.strip_prefix('['))
                    .and_then(|r| r.strip_suffix(']'))
                    .expect("one-line issues array");
                issues = Some(
                    list.split(',')
                        .map(|s| s.trim().trim_matches('"').to_string())
                        .filter(|s| !s.is_empty())
                        .collect(),
                );
            }
        }
        rows.push(MapRow {
            mesa_name: name.expect("row has mesa_name"),
            status: status.expect("row has status"),
            transform: transform.expect("row has transform"),
            issues: issues.expect("row has issues"),
        });
    }
    rows
}

/// Note: both `BINARY_FIELD_CATALOG` and `fields.toml` are derived from the
/// same migration-map source, so this test guards sync drift between the two
/// generated artifacts rather than independent upstream truth. Upstream
/// declaration types and ranks are checked separately against
/// `tests/fixtures/mesa_field_types_26_4_1.tsv` below.
#[test]
fn binary_field_catalog_rows_equal_migration_map_fragment_rows() {
    let rows = load_map_rows();
    let catalog = binary_field_catalog();
    assert_eq!(catalog.len(), rows.len(), "row counts differ");
    let by_name: BTreeMap<&str, &MapRow> =
        rows.iter().map(|r| (r.mesa_name.as_str(), r)).collect();
    assert_eq!(by_name.len(), rows.len(), "duplicate mesa_name in fragment");
    for d in catalog {
        let row = by_name
            .get(d.mesa_name)
            .unwrap_or_else(|| panic!("{} not in fragment", d.mesa_name));
        assert_eq!(d.status, row.status, "{}: status", d.mesa_name);
        assert_eq!(d.transform, row.transform, "{}: transform", d.mesa_name);
        let issues: Vec<&str> = row.issues.iter().map(String::as_str).collect();
        assert_eq!(d.issues, issues.as_slice(), "{}: issues", d.mesa_name);
        assert_eq!(
            d.readable,
            d.unavailable_reason.is_empty(),
            "{}: a readable row has no reason and an unreadable row has one",
            d.mesa_name
        );
    }
}

#[test]
fn binary_get_field_returns_value_for_readable_rows_and_declared_error_otherwise(
) {
    let sys = common::build_rlof_binary_with(2.0, 1.4, 5.0);
    let mut failures = Vec::new();
    for d in binary_field_catalog() {
        let bare = d
            .mesa_name
            .trim_start_matches("binary:")
            .to_ascii_uppercase();
        match (d.readable, binary_get_field(&sys, &bare)) {
            (true, Ok(_)) => {}
            (
                false,
                Err(FieldLookupError::Unavailable {
                    suite,
                    name,
                    status,
                    reason,
                    issues,
                }),
            ) => {
                if suite != "binary"
                    || name != d.mesa_name
                    || status != d.status
                    || reason != d.unavailable_reason
                    || issues != d.issues
                {
                    failures.push(format!(
                        "{}: wrong Unavailable payload ({suite}, {name}, {status})",
                        d.mesa_name
                    ));
                }
            }
            (readable, other) => failures.push(format!(
                "{}: readable={readable} but got {other:?}",
                d.mesa_name
            )),
        }
    }
    assert!(
        failures.is_empty(),
        "{} rows:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// Known frozen-accessor type departures relative to MESA `26.4.1`
/// `binary/public/binary_data.inc` (tracked in `#2255`; `#2245`).
const KNOWN_BINARY_TYPE_DEPARTURES: [&str; 2] = [
    "binary:ce_b_initial_model_number",
    "binary:ce_initial_model_number",
];

fn load_mesa_field_types() -> BTreeMap<(String, String), (String, usize)> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/mesa_field_types_26_4_1.tsv");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let mut map = BTreeMap::new();
    for line in text.lines() {
        if line.starts_with('#') || line.starts_with("scope\t") {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() != 6 || (cols[0] != "binary" && cols[0] != "star") {
            continue;
        }
        let rank: usize = cols[3].parse().expect("numeric rank");
        map.entry((cols[0].to_string(), cols[1].to_ascii_lowercase()))
            .or_insert_with(|| (cols[2].to_string(), rank));
    }
    map
}

fn value_matches_fortran(
    val: &StarFieldValue,
    ftype: &str,
    rank: usize,
) -> bool {
    if matches!(val, StarFieldValue::None) && rank == 0 {
        return true;
    }
    match rank {
        0 => match ftype {
            "real(dp)" => matches!(val, StarFieldValue::F64(_)),
            "integer" | "integer(8)" => {
                matches!(val, StarFieldValue::I64(_) | StarFieldValue::Usize(_))
            }
            "logical" => matches!(val, StarFieldValue::Bool(_)),
            "character" => matches!(val, StarFieldValue::Str(_)),
            _ => true,
        },
        1 => match ftype {
            "real(dp)" => matches!(val, StarFieldValue::F64Vec(_)),
            "integer" | "integer(8)" => matches!(val, StarFieldValue::I64Vec(_)),
            "logical" => matches!(val, StarFieldValue::BoolVec(_)),
            "character" => matches!(val, StarFieldValue::StrVec(_)),
            _ => true,
        },
        _ => true,
    }
}

#[test]
fn binary_get_field_types_and_ranks_match_mesa_inc_fixture() {
    let decls = load_mesa_field_types();
    let sys = common::build_rlof_binary_with(2.0, 1.4, 5.0);
    let mut checked = 0_usize;
    let mut known_hit = 0_usize;
    let mut mismatches = Vec::new();
    for d in binary_field_catalog() {
        if !d.readable {
            continue;
        }
        let bare = d
            .mesa_name
            .trim_start_matches("binary:")
            .to_ascii_lowercase();
        let Some((ftype, rank)) = decls
            .get(&("binary".to_string(), bare.clone()))
            .or_else(|| decls.get(&("star".to_string(), bare.clone())))
        else {
            continue;
        };
        let got = binary_get_field(&sys, d.mesa_name)
            .unwrap_or_else(|e| panic!("{}: {e}", d.mesa_name));
        let ok = value_matches_fortran(&got, ftype, *rank);
        if KNOWN_BINARY_TYPE_DEPARTURES
            .iter()
            .any(|k| k.eq_ignore_ascii_case(d.mesa_name))
        {
            if !ok {
                known_hit += 1;
            }
            continue;
        }
        if !ok {
            mismatches.push(format!(
                "{}: declared {ftype} rank={rank}, got {got:?}",
                d.mesa_name
            ));
        }
        checked += 1;
    }
    assert!(checked >= 80, "only {checked} binary fields type-checked");
    assert_eq!(
        known_hit,
        KNOWN_BINARY_TYPE_DEPARTURES.len(),
        "stale entry in KNOWN_BINARY_TYPE_DEPARTURES"
    );
    assert!(
        mismatches.is_empty(),
        "{} type/rank mismatches:\n{}",
        mismatches.len(),
        mismatches.join("\n")
    );
}

#[test]
fn binary_get_field_unknown_or_star_prefixed_names_return_unmapped_error() {
    let sys = common::build_rlof_binary_with(2.0, 1.4, 5.0);
    for name in ["", "binary:", "star:separation", "separationx"] {
        match binary_get_field(&sys, name) {
            Err(FieldLookupError::Unmapped { suite, name: got }) => {
                assert_eq!(suite, "binary");
                assert_eq!(got, name.trim());
            }
            other => panic!("{name:?}: expected Unmapped, got {other:?}"),
        }
    }
}
