// SPDX-License-Identifier: GPL-3.0-or-later
//! Contract tests for the generic `s%` field accessor (`#1832`, `#2245`)
//! against the migration-map fragment
//! `benchmarks/migration_map/fields_star.toml`, the declared public contract
//! of every MESA `26.4.1` `star_info` field name, and against MESA's own
//! `star/defaults/star_job.defaults` and `controls.defaults`.
//!
//! Every row of the fragment is requested by name from a model loaded from
//! MESA's bundled 1 Msun ZAMS file: a row marked readable must return a value,
//! and every other row must return the explicit `Unavailable` error carrying
//! the fragment's status and issue links.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::PathBuf;

use spyres_schema::{parse_defaults_file, ControlValue};
use spyres_star::{
    load_zams_model, star_field_catalog, star_get_field, FieldLookupError,
    StarControls, StarFieldValue, StarJobControls, StarModel,
};
use spyres_utils::require_mesa_test_input_path;

use crate::eos_kap_override_2245::fortran_default;

/// One `[[rows]]` entry of `fields_star.toml`.
struct MapRow {
    mesa_name: String,
    status: String,
    transform: String,
    issues: Vec<String>,
}

fn fields_star_toml() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/migration_map/fields_star.toml")
}

fn load_map_rows() -> Vec<MapRow> {
    let path = fields_star_toml();
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let doc: toml_edit::DocumentMut =
        text.parse().expect("fields_star.toml parses as TOML");
    let rows = doc["rows"]
        .as_array_of_tables()
        .expect("fields_star.toml has [[rows]]");
    rows.iter()
        .map(|t| {
            let s = |k: &str| {
                t.get(k)
                    .and_then(|v| v.as_str())
                    .unwrap_or_else(|| panic!("row lacks string `{k}`"))
                    .to_string()
            };
            let issues = t
                .get("issues")
                .and_then(|v| v.as_array())
                .map_or_else(Vec::new, |a| {
                    a.iter()
                        .map(|x| x.as_str().expect("issue string").to_string())
                        .collect()
                });
            MapRow {
                mesa_name: s("mesa_name"),
                status: s("status"),
                transform: s("transform"),
                issues,
            }
        })
        .collect()
}

fn zams_model() -> StarModel {
    load_zams_model(StarControls::default(), StarJobControls::default())
        .expect("bundled 1 Msun ZAMS model loads")
}

/// Note: both `STAR_FIELD_CATALOG` and `fields_star.toml` are derived from
/// the same migration-map source, so this test guards sync drift between the
/// two generated artifacts rather than independent upstream truth. Upstream
/// declaration types and ranks are checked separately against
/// `tests/fixtures/mesa_field_types_26_4_1.tsv` below.
#[test]
fn star_field_catalog_rows_equal_migration_map_fragment_rows() {
    let rows = load_map_rows();
    let catalog = star_field_catalog();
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
        if matches!(d.status, "not_applicable" | "unused" | "deferred") {
            assert!(
                !d.readable,
                "{}: status {} is readable",
                d.mesa_name, d.status
            );
        }
    }
}

#[test]
fn star_get_field_returns_value_for_readable_rows_and_declared_error_otherwise()
{
    let model = zams_model();
    let mut failures = Vec::new();
    for d in star_field_catalog() {
        // Request by the bare, upper-cased name: lookup is case-insensitive
        // and accepts names without the `star:` prefix.
        let bare = d.mesa_name.trim_start_matches("star:").to_ascii_uppercase();
        let got = star_get_field(&model, &bare);
        match (d.readable, got) {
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
                if suite != "star"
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

/// Known frozen-accessor type/rank departures relative to MESA `26.4.1` `.inc`
/// declarations observed on a fresh ZAMS model (tracked in `#2255`; `#2245`).
/// Do not add entries without citing the `.inc` line and an open issue.
///
/// Note: `star:termination_code` (`star_data_step_work.inc:1013`, MESA
/// `integer`) is also a departure when set (`Str`), but returns `None` on a
/// fresh ZAMS model so it is omitted here to avoid a stale-entry failure.
const KNOWN_TYPE_SHAPE_DEPARTURES: [&str; 11] = [
    "star:d_eps_grav_dx",
    "star:diffusion_d_self",
    "star:diffusion_dx",
    "star:dlnE_dxa_for_partials",
    "star:dlnPeos_dxa_for_partials",
    "star:edv",
    "star:extra_diffusion_factor",
    "star:g_rad",
    "star:system_clock_at_start_of_step",
    "star:typical_charge",
    "star:v_rad",
];

fn load_mesa_field_types(
    target_scope: &str,
) -> BTreeMap<String, (String, usize)> {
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
        if cols.len() != 6 || cols[0] != target_scope {
            continue;
        }
        let rank: usize = cols[3].parse().expect("numeric rank");
        map.entry(cols[1].to_ascii_lowercase())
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
            t if t.starts_with("type(auto_diff") => {
                matches!(val, StarFieldValue::F64(_))
            }
            _ => true,
        },
        1 => match ftype {
            "real(dp)" => matches!(val, StarFieldValue::F64Vec(_)),
            "integer" | "integer(8)" => matches!(val, StarFieldValue::I64Vec(_)),
            "logical" => matches!(val, StarFieldValue::BoolVec(_)),
            "character" => matches!(val, StarFieldValue::StrVec(_)),
            t if t.starts_with("type(auto_diff") => {
                matches!(val, StarFieldValue::F64Vec(_))
            }
            _ => true,
        },
        2 => match ftype {
            "real(dp)" => matches!(val, StarFieldValue::F64Matrix { .. }),
            _ => true,
        },
        _ => true,
    }
}

#[test]
fn star_get_field_types_and_ranks_match_mesa_inc_fixture() {
    let decls = load_mesa_field_types("star");
    let mut model = zams_model();
    // Bare `load_zams_model` skips `set_net`/`set_rate_factors`, leaving
    // `aux.rate_factors` unallocated (`HydroAuxState::new` — our fixture state,
    // not MESA's behavior, which runs `set_net`/`set_rate_factors` on load in
    // `star/job/run_star_support.f90:1476-1527`).
    assert!(
        matches!(
            star_get_field(&model, "star:rate_factors"),
            Ok(StarFieldValue::None)
        ),
        "expected unallocated aux.rate_factors before set_rate_factors"
    );
    let net_info = spyres_star::micro::micro::resolve_model_net(&model)
        .expect("resolve ZAMS network");
    spyres_star::micro::net::set_rate_factors(&mut model, &net_info)
        .expect("populate aux.rate_factors via set_rate_factors");
    let mut checked = 0_usize;
    let mut mismatches = Vec::new();
    let mut known_hit = 0_usize;
    for d in star_field_catalog() {
        if !d.readable {
            continue;
        }
        let bare = d.mesa_name.trim_start_matches("star:").to_ascii_lowercase();
        let Some((ftype, rank)) = decls.get(&bare) else {
            continue;
        };
        let got = star_get_field(&model, d.mesa_name)
            .unwrap_or_else(|e| panic!("{}: {e}", d.mesa_name));
        let ok = value_matches_fortran(&got, ftype, *rank);
        if KNOWN_TYPE_SHAPE_DEPARTURES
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
    assert!(checked >= 800, "only {checked} star fields type-checked");
    assert_eq!(
        known_hit,
        KNOWN_TYPE_SHAPE_DEPARTURES.len(),
        "stale entry in KNOWN_TYPE_SHAPE_DEPARTURES"
    );
    assert!(
        mismatches.is_empty(),
        "{} type/rank mismatches:\n{}",
        mismatches.len(),
        mismatches.join("\n")
    );
}

#[test]
fn star_get_field_unknown_names_return_unmapped_error_with_display_text() {
    let model = zams_model();
    for name in [
        "",
        "star:",
        "binary:star_age",
        "star_agex",
        "star::star_age",
    ] {
        match star_get_field(&model, name) {
            Err(FieldLookupError::Unmapped { suite, name: got }) => {
                assert_eq!(suite, "star");
                assert_eq!(
                    FieldLookupError::Unmapped {
                        suite,
                        name: got.clone()
                    }
                    .to_string(),
                    format!("unmapped star field '{got}'")
                );
            }
            other => panic!("{name:?}: expected Unmapped, got {other:?}"),
        }
    }
    let err = star_get_field(&model, "AF1").expect_err("AF1 is not applicable");
    assert_eq!(
        err.to_string(),
        "star field 'star:AF1' is unavailable (status=not_applicable): \
         not applicable in SPYRES (no Rust state field)"
    );
    let err = star_get_field(&model, "mass_correction_start")
        .expect_err("deferred row");
    let text = err.to_string();
    assert!(
        text.starts_with(
            "star field 'star:mass_correction_start' is unavailable \
             (status=deferred, issues=#1698"
        ),
        "{text}"
    );
}

/// Rows whose fragment transform reads a `&star_job` control of the same
/// MESA name: on a model built from default controls the accessor must
/// return the value of `star/defaults/star_job.defaults`.
#[test]
fn star_get_field_job_rows_equal_mesa_star_job_defaults() {
    let Some(path) =
        require_mesa_test_input_path("star/defaults/star_job.defaults")
    else {
        return;
    };
    let text = std::fs::read_to_string(&path).expect("read star_job.defaults");
    let file_lines: Vec<&str> = text.lines().collect();
    // MESA compiles the file into its source, so literal kinds follow
    // Fortran (`star_job_ctrls_io.f90:1129`).
    let defaults: BTreeMap<String, ControlValue> = parse_defaults_file(&path)
        .expect("star_job.defaults parses")
        .iter()
        .map(|e| (e.name.to_ascii_lowercase(), fortran_default(e, &file_lines)))
        .collect();
    let model = StarModel::new(
        2,
        Vec::new(),
        StarJobControls::default(),
        StarControls::default(),
    );
    let mut compared = 0;
    for row in load_map_rows() {
        let Some(target) = row
            .transform
            .strip_prefix("field:job.")
            .or_else(|| row.transform.strip_prefix("alias:job."))
        else {
            continue;
        };
        let Some(expected) = defaults.get(target) else {
            continue;
        };
        let got = star_get_field(&model, &row.mesa_name)
            .unwrap_or_else(|e| panic!("{}: {e}", row.mesa_name));
        let ok = match (expected.clone(), got.clone()) {
            (ControlValue::Float(x), StarFieldValue::F64(y)) => {
                x.to_bits() == y.to_bits()
            }
            // Fortran converts an integer literal such as `0` assigned to a
            // `real(dp)` control to the same real value.
            #[allow(clippy::cast_precision_loss)]
            (ControlValue::Integer(x), StarFieldValue::F64(y)) => {
                (x as f64).to_bits() == y.to_bits()
            }
            (ControlValue::Integer(x), StarFieldValue::I64(y)) => x == y,
            (ControlValue::Integer(x), StarFieldValue::Usize(y)) => {
                usize::try_from(x).ok() == Some(y)
            }
            (ControlValue::Logical(x), StarFieldValue::Bool(y)) => x == y,
            (ControlValue::String(x), StarFieldValue::Str(y)) => x == y,
            _ => false,
        };
        assert!(
            ok,
            "{}: MESA default {expected:?}, got {got:?}",
            row.mesa_name
        );
        compared += 1;
    }
    assert!(compared >= 10, "only {compared} job rows compared");
}
