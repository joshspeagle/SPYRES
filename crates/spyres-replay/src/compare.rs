// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit comparison of replayed outputs with captured MESA outputs.

use std::collections::BTreeMap;

use crate::record::{MesaAd, Record, Value, STAR_AD_LANES};

/// Distance in units in the last place between two doubles, ordering the
/// bit patterns as signed magnitudes (`+0.0` and `-0.0` are one apart).
/// `u64::MAX` when exactly one is NaN.
#[must_use]
pub fn ulp_distance(a: f64, b: f64) -> u64 {
    if a.is_nan() || b.is_nan() {
        return if a.is_nan() && b.is_nan() {
            0
        } else {
            u64::MAX
        };
    }
    let key = |x: f64| -> i128 {
        let bits = x.to_bits();
        let mag = i128::from(bits & !(1_u64 << 63));
        if bits >> 63 == 0 {
            mag
        } else {
            -mag - 1
        }
    };
    u64::try_from((key(a) - key(b)).unsigned_abs()).unwrap_or(u64::MAX)
}

/// One output component that differs between MESA and `SPYRES`.
#[derive(Debug, Clone, PartialEq)]
pub struct Mismatch {
    /// Output field name (schema name).
    pub field: String,
    /// `None` for the value, `Some(lane)` (1-based, MESA numbering) for a
    /// `d1Array` partial.
    pub lane: Option<usize>,
    /// MESA's value.
    pub mesa: f64,
    /// `SPYRES`'s value.
    pub spyres: f64,
}

impl Mismatch {
    /// One-line description with both bit patterns.
    #[must_use]
    pub fn describe(&self) -> String {
        let comp = self
            .lane
            .map_or_else(|| "val".to_string(), |l| format!("d1Array({l})"));
        format!(
            "{}%{}: MESA {:016X} ({:e}) SPYRES {:016X} ({:e}), {} ulp",
            self.field,
            comp,
            self.mesa.to_bits(),
            self.mesa,
            self.spyres.to_bits(),
            self.spyres,
            ulp_distance(self.mesa, self.spyres)
        )
    }
}

/// Collects the differing components of one replayed call.
#[derive(Debug, Default)]
pub struct CallDiff {
    /// Every differing output component.
    pub mismatches: Vec<Mismatch>,
    /// Integer or flag outputs that differ, as `field: MESA x SPYRES y`.
    pub discrete: Vec<String>,
}

impl CallDiff {
    /// Compares a real output bit for bit.
    pub fn real(&mut self, field: &str, mesa: f64, spyres: f64) {
        if mesa.to_bits() != spyres.to_bits() {
            self.mismatches.push(Mismatch {
                field: field.to_string(),
                lane: None,
                mesa,
                spyres,
            });
        }
    }

    /// Compares an auto-diff output's value and all lanes bit for bit.
    pub fn ad(&mut self, field: &str, mesa: &MesaAd, spyres: &MesaAd) {
        self.real(field, mesa.val, spyres.val);
        for lane in 0..STAR_AD_LANES {
            if mesa.d1[lane].to_bits() != spyres.d1[lane].to_bits() {
                self.mismatches.push(Mismatch {
                    field: field.to_string(),
                    lane: Some(lane + 1),
                    mesa: mesa.d1[lane],
                    spyres: spyres.d1[lane],
                });
            }
        }
    }

    /// Compares an integer or flag output.
    pub fn discrete<T: PartialEq + std::fmt::Debug + ?Sized>(
        &mut self,
        field: &str,
        mesa: &T,
        spyres: &T,
    ) {
        if mesa != spyres {
            self.discrete
                .push(format!("{field}: MESA {mesa:?} SPYRES {spyres:?}"));
        }
    }

    /// Compares a dense integer vector bit/value for bit, elementwise.
    pub fn int_vec<F>(
        &mut self,
        field: &str,
        mesa: &[i64],
        spyres: &[i64],
        label_fn: F,
    ) where
        F: Fn(&str, usize) -> String,
    {
        if mesa.len() != spyres.len() {
            self.discrete(&format!("{field}.len"), &mesa.len(), &spyres.len());
        }
        for (i, (m, s)) in mesa.iter().zip(spyres).enumerate() {
            self.discrete(&label_fn(field, i), m, s);
        }
    }

    /// Compares a dense real vector bit for bit, elementwise.
    pub fn real_vec<F>(
        &mut self,
        field: &str,
        mesa: &[f64],
        spyres: &[f64],
        label_fn: F,
    ) where
        F: Fn(&str, usize) -> String,
    {
        if mesa.len() != spyres.len() {
            self.discrete(&format!("{field}.len"), &mesa.len(), &spyres.len());
        }
        for (i, (m, s)) in mesa.iter().zip(spyres).enumerate() {
            self.real(&label_fn(field, i), *m, *s);
        }
    }

    /// Compares two sparse real vectors `(len, sorted 1-based entries)` bit
    /// for bit without materialising dense buffers.
    pub fn sparse_vec<F>(
        &mut self,
        field: &str,
        mesa: (usize, &[(usize, f64)]),
        spyres: (usize, &[(usize, f64)]),
        label_fn: F,
    ) where
        F: Fn(&str, usize) -> String,
    {
        if mesa.0 != spyres.0 {
            self.discrete(&format!("{field}.len"), &mesa.0, &spyres.0);
        }
        let (mut i, mut j) = (0_usize, 0_usize);
        while i < mesa.1.len() || j < spyres.1.len() {
            let mi = mesa.1.get(i).map_or(usize::MAX, |&(idx, _)| idx);
            let sj = spyres.1.get(j).map_or(usize::MAX, |&(idx, _)| idx);
            let (idx, mv, sv) = match mi.cmp(&sj) {
                std::cmp::Ordering::Less => {
                    let v = mesa.1[i].1;
                    i += 1;
                    (mi, v, 0.0_f64)
                }
                std::cmp::Ordering::Greater => {
                    let v = spyres.1[j].1;
                    j += 1;
                    (sj, 0.0_f64, v)
                }
                std::cmp::Ordering::Equal => {
                    let mv = mesa.1[i].1;
                    let sv = spyres.1[j].1;
                    i += 1;
                    j += 1;
                    (mi, mv, sv)
                }
            };
            if idx > 0 {
                self.real(&label_fn(field, idx - 1), mv, sv);
            }
        }
    }

    /// Compares a captured or decoded [`Value`] bit for bit against another.
    pub fn value<F>(
        &mut self,
        field: &str,
        mesa: &Value,
        spyres: &Value,
        label_fn: &F,
    ) where
        F: Fn(&str, usize) -> String,
    {
        match (mesa, spyres) {
            (Value::Missing, Value::Missing) => {}
            (Value::Real(m), Value::Real(s)) => self.real(field, *m, *s),
            (Value::Ad(m), Value::Ad(s)) => self.ad(field, m, s),
            (Value::Int(m), Value::Int(s)) => self.discrete(field, m, s),
            (Value::Logical(m), Value::Logical(s)) => {
                self.discrete(field, m, s);
            }
            (Value::Str(m), Value::Str(s)) => self.discrete(field, m, s),
            (Value::Vec(m), Value::Vec(s)) => {
                self.real_vec(field, m, s, label_fn);
            }
            (Value::IntVec(m), Value::IntVec(s)) => {
                self.int_vec(field, m, s, label_fn);
            }
            (
                Value::SparseVec {
                    len: ml,
                    entries: me,
                },
                Value::SparseVec {
                    len: sl,
                    entries: se,
                },
            ) => self.sparse_vec(field, (*ml, me), (*sl, se), label_fn),
            (Value::SparseVec { len, entries }, Value::Vec(dense)) => {
                self.sparse_vs_dense(
                    field,
                    (*len, entries),
                    dense,
                    true,
                    label_fn,
                );
            }
            (Value::Vec(dense), Value::SparseVec { len, entries }) => {
                self.sparse_vs_dense(
                    field,
                    (*len, entries),
                    dense,
                    false,
                    label_fn,
                );
            }
            _ => self.discrete(
                &format!("{field}.type"),
                value_kind(mesa),
                value_kind(spyres),
            ),
        }
    }

    fn sparse_vs_dense<F>(
        &mut self,
        field: &str,
        sparse: (usize, &[(usize, f64)]),
        dense: &[f64],
        sparse_is_mesa: bool,
        label_fn: &F,
    ) where
        F: Fn(&str, usize) -> String,
    {
        if sparse.0 != dense.len() {
            self.discrete(&format!("{field}.len"), &sparse.0, &dense.len());
        }
        let n = sparse.0.min(dense.len());
        let mut cursor = 0_usize;
        for (i, &dv) in dense.iter().take(n).enumerate() {
            let one_based = i + 1;
            let sv = match sparse.1.get(cursor) {
                Some(&(idx, v)) if idx == one_based => {
                    cursor += 1;
                    v
                }
                _ => 0.0_f64,
            };
            let (mv, syv) = if sparse_is_mesa { (sv, dv) } else { (dv, sv) };
            self.real(&label_fn(field, i), mv, syv);
        }
    }

    /// True when every compared output is identical.
    #[must_use]
    pub fn identical(&self) -> bool {
        self.mismatches.is_empty() && self.discrete.is_empty()
    }
}

/// Per-field tally over many calls.
#[derive(Debug, Default, Clone)]
pub struct FieldTally {
    /// Calls in which the value differs.
    pub val_calls: usize,
    /// Largest value difference in ulp.
    pub val_max_ulp: u64,
    /// Calls in which at least one partial differs.
    pub d1_calls: usize,
    /// Largest partial difference in ulp.
    pub d1_max_ulp: u64,
}

/// Running summary of one record family.
#[derive(Debug, Default)]
pub struct FamilySummary {
    /// Records replayed.
    pub calls: usize,
    /// Records whose outputs are all identical.
    pub identical: usize,
    /// Records the kernel could not be run on (context and reason).
    pub not_replayed: Vec<String>,
    /// First differing record in file order (context and differences).
    pub first: Option<(String, CallDiff)>,
    /// Earliest differing record by `(run, model, solver_iter, k)`.
    pub earliest: Option<((i64, i64, i64, i64), String)>,
    /// Tallies per output field.
    pub fields: BTreeMap<String, FieldTally>,
    /// Tallies of discrete outputs (`field` to calls differing).
    pub discrete: BTreeMap<String, usize>,
}

impl FamilySummary {
    /// Adds one replayed call using the default `(site, model, solver_iter, k)`
    /// call-key fields.
    pub fn add(&mut self, rec: &Record, diff: CallDiff) {
        self.add_for(rec, diff, &["site", "model", "solver_iter", "k"]);
    }

    /// Adds one replayed call using explicit call-key field names for ordering
    /// and context labels.
    pub fn add_for(
        &mut self,
        rec: &Record,
        diff: CallDiff,
        key_fields: &[&str],
    ) {
        self.calls += 1;
        if diff.identical() {
            self.identical += 1;
            return;
        }
        let mut seen_val = std::collections::BTreeSet::new();
        let mut seen_d1 = std::collections::BTreeSet::new();
        for m in &diff.mismatches {
            let t = self.fields.entry(m.field.clone()).or_default();
            let ulp = ulp_distance(m.mesa, m.spyres);
            if m.lane.is_none() {
                if seen_val.insert(m.field.clone()) {
                    t.val_calls += 1;
                }
                t.val_max_ulp = t.val_max_ulp.max(ulp);
            } else {
                if seen_d1.insert(m.field.clone()) {
                    t.d1_calls += 1;
                }
                t.d1_max_ulp = t.d1_max_ulp.max(ulp);
            }
        }
        for d in &diff.discrete {
            let name = d.split(':').next().unwrap_or(d).to_string();
            *self.discrete.entry(name).or_default() += 1;
        }
        let mut int_keys = [i64::MAX; 3];
        let mut slot = 0_usize;
        for &name in key_fields {
            if name == "site" {
                continue;
            }
            if slot >= int_keys.len() {
                break;
            }
            if let Some(Value::Int(v)) = rec.value(name) {
                int_keys[slot] = *v;
                slot += 1;
            }
        }
        let key = (
            i64::try_from(rec.run).unwrap_or(i64::MAX),
            int_keys[0],
            int_keys[1],
            int_keys[2],
        );
        let ctx = rec.context_for(key_fields);
        if self.earliest.as_ref().is_none_or(|(k, _)| key < *k) {
            self.earliest = Some((key, ctx.clone()));
        }
        if self.first.is_none() {
            self.first = Some((ctx, diff));
        }
    }
}

fn value_kind(v: &Value) -> &'static str {
    match v {
        Value::Missing => "missing",
        Value::Int(_) => "i",
        Value::Logical(_) => "l",
        Value::Str(_) => "s",
        Value::Real(_) => "r",
        Value::Ad(_) => "a",
        Value::Vec(_) => "v",
        Value::IntVec(_) => "iv",
        Value::SparseVec { .. } => "sv",
    }
}
