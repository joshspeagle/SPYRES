// SPDX-License-Identifier: GPL-3.0-or-later
//! Cross-check of the two MESA-name maps onto `StarModel` storage (`#2245`).
//!
//! The generic accessor `star_get_field` (`#1832`) is generated from the
//! migration-map fragment `fields_star.toml`; the replay [`FIELD_MAP`] is
//! generated separately, from the MESA `26.4.1` state-capture specification
//! and the `StarModel` type tree. For every MESA name both maps read, a
//! distinct value is written into each cell through the replay map and the
//! accessor must return exactly that value at that cell: a name that the
//! two maps send to different storage fails.

use spyres_replay::record::Value;
use spyres_replay_state::FIELD_MAP;
use spyres_star::{
    star_field_catalog, star_get_field, StarControls, StarFieldValue,
    StarJobControls, StarModel,
};

const NZ: usize = 5;

/// Solver-variable slots that the accessor returns 0-based while MESA's
/// `s%i_lnd`, ... and the replay map are 1-based. This differs from MESA and
/// is reported on `#2245` for a decision. These names are left out here,
/// pending that decision, and nowhere else.
const KNOWN_SLOT_OFFSET: [&str; 8] = [
    "i_dlnd_dt",
    "i_dlnE_dt",
    "i_dv_dt",
    "i_equL",
    "i_lnd",
    "i_lnR",
    "i_lnT",
    "i_lum",
];

fn new_model() -> StarModel {
    StarModel::new(
        NZ,
        Vec::new(),
        StarJobControls::default(),
        StarControls::default(),
    )
}

/// The distinct value written at cell `cell` of map entry `entry`, shaped
/// like the value the replay map reads there.
fn probe(shape: &Value, entry: usize, cell: usize) -> Option<Value> {
    #[allow(clippy::cast_precision_loss)]
    let value = 1.0e3 * (entry as f64 + 1.0) + cell as f64 + 0.25;
    match shape {
        Value::Real(_) => Some(Value::Real(value)),
        // Auto-diff storage: the accessor returns the value lane.
        Value::Ad(ad) => {
            let mut lanes = ad.clone();
            lanes.val = value;
            Some(Value::Ad(lanes))
        }
        Value::Logical(_) => Some(Value::Logical((entry + cell) % 2 == 1)),
        Value::Int(_) => {
            Some(Value::Int(i64::try_from(entry * 10 + cell + 1).ok()?))
        }
        _ => None,
    }
}

fn readable_in_accessor(mesa: &str) -> bool {
    let want = format!("star:{mesa}").to_ascii_lowercase();
    star_field_catalog()
        .iter()
        .any(|d| d.readable && d.mesa_name.to_ascii_lowercase() == want)
}

/// The accessor's value at cell `k` as a replay value, for per-cell
/// accessor results, or the scalar itself.
fn accessor_at(v: &StarFieldValue, k: usize) -> Option<Value> {
    match v {
        StarFieldValue::F64(x) => Some(Value::Real(*x)),
        StarFieldValue::Bool(b) => Some(Value::Logical(*b)),
        StarFieldValue::I64(i) => Some(Value::Int(*i)),
        StarFieldValue::Usize(u) => Some(Value::Int(i64::try_from(*u).ok()?)),
        StarFieldValue::F64Vec(xs) => xs.get(k).map(|x| Value::Real(*x)),
        StarFieldValue::BoolVec(xs) => xs.get(k).map(|b| Value::Logical(*b)),
        StarFieldValue::I64Vec(xs) => xs.get(k).map(|i| Value::Int(*i)),
        _ => None,
    }
}

fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Real(x), Value::Real(y)) => x.to_bits() == y.to_bits(),
        (Value::Real(x), Value::Ad(y)) => x.to_bits() == y.val.to_bits(),
        (Value::Logical(x), Value::Logical(y)) => x == y,
        (Value::Int(x), Value::Int(y)) => x == y,
        _ => false,
    }
}

#[test]
fn star_get_field_reads_the_storage_the_replay_field_map_writes() {
    let mut compared = Vec::new();
    let mut not_compared = Vec::new();
    let mut mismatches = Vec::new();
    for (e, f) in FIELD_MAP.iter().enumerate() {
        if !readable_in_accessor(f.mesa) || KNOWN_SLOT_OFFSET.contains(&f.mesa)
        {
            continue;
        }
        let mut m = new_model();
        let shape = (f.get)(&m, 0, NZ);
        let Some(first) = probe(&shape, e, 0) else {
            not_compared.push(format!("{} (replay shape {shape:?})", f.mesa));
            continue;
        };
        let scalar = matches!(
            star_get_field(&m, f.mesa),
            Ok(StarFieldValue::F64(_)
                | StarFieldValue::Bool(_)
                | StarFieldValue::I64(_)
                | StarFieldValue::Usize(_))
        );
        let cells = if scalar { 1 } else { NZ };
        let mut written = Vec::new();
        for k in 0..cells {
            let v = if k == 0 {
                first.clone()
            } else {
                probe(&shape, e, k).expect("same shape")
            };
            match (f.set)(&mut m, k, &v) {
                Ok(()) => written.push((k, v)),
                Err(err) => {
                    not_compared.push(format!("{}: set k={k}: {err}", f.mesa));
                    break;
                }
            }
        }
        if written.len() != cells {
            continue;
        }
        let got = star_get_field(&m, f.mesa)
            .unwrap_or_else(|err| panic!("{}: {err}", f.mesa));
        for (k, v) in &written {
            match accessor_at(&got, *k) {
                Some(a) if same(&a, v) => {}
                other => mismatches.push(format!(
                    "{} cell {k}: wrote {v:?} via {}, accessor gives {other:?}",
                    f.mesa, f.rust
                )),
            }
        }
        compared.push(f.mesa);
    }
    assert!(
        mismatches.is_empty(),
        "{} mismatches:\n{}",
        mismatches.len(),
        mismatches.join("\n")
    );
    eprintln!(
        "compared {} names; not compared {}:\n{}",
        compared.len(),
        not_compared.len(),
        not_compared.join("\n")
    );
    assert!(compared.len() >= 220, "only {} compared", compared.len());
}
