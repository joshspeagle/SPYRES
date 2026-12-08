// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA `26.4.1` round-2 0-ULP oracle replay for the `star` RSP and pulse
//! routines (`#1575`, tracks `#1100`).
//!
//! Every data row of
//! `benchmarks/fortran_mesa/star_rsp_r2_oracles/mesa_26_4_1_star_rsp_r2_oracles.tsv`
//! (written by `gen_star_rsp_r2_oracles.f90` against the pristine MESA
//! `libstar.a`) is consumed: `in` rows seed the Rust state and `out` rows are
//! compared bit for bit with `f64::to_bits`.

mod kernels;
mod micro;
mod misc;
mod pulse;
mod pulse_utils;
mod rsp2;
mod step_eqns;

use std::collections::HashMap;

const ORACLE_TSV: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/star_rsp_r2_oracles/",
    "mesa_26_4_1_star_rsp_r2_oracles.tsv"
));

/// Maximum number of mismatches printed in the failure report.
const MAX_REPORTED_FAILURES: usize = 200;

/// One parsed oracle row.
struct Row {
    case: String,
    role: String,
    field: String,
    /// IEEE-754 bit pattern for `val` rows.
    bits: Option<u64>,
    /// Integer payload for `int` rows.
    int: Option<i64>,
}

/// Oracle table with per-row consumption tracking.
pub(crate) struct Oracle {
    rows: Vec<Row>,
    index: HashMap<(String, String, String), usize>,
    consumed: Vec<bool>,
    failures: Vec<String>,
}

/// Field name `name(k)` for a star array at MESA cell index `k` (1-based).
pub(crate) fn fk(name: &str, k: usize) -> String {
    format!("{name}({k})")
}

/// Field name `name[i]` for an RSP work array at Smolec index `i`.
pub(crate) fn fi(name: &str, i: usize) -> String {
    format!("{name}[{i}]")
}

impl Oracle {
    pub(crate) fn load_from(tsv: &str) -> Self {
        let mut rows = Vec::new();
        let mut index = HashMap::new();
        for raw in tsv.lines() {
            if raw.is_empty()
                || raw.starts_with('#')
                || raw.starts_with("case_id")
            {
                continue;
            }
            let cols: Vec<&str> = raw.split('\t').collect();
            assert!(cols.len() >= 6, "malformed oracle row: {raw}");
            let (bits, int) = match cols[3] {
                "val" => {
                    let hex = cols[4].trim_start_matches("0x");
                    let b = u64::from_str_radix(hex, 16)
                        .unwrap_or_else(|e| panic!("bad hex in {raw}: {e}"));
                    (Some(b), None)
                }
                "int" => {
                    let v: i64 = cols[5]
                        .trim()
                        .parse()
                        .unwrap_or_else(|e| panic!("bad int in {raw}: {e}"));
                    (None, Some(v))
                }
                other => panic!("unknown part '{other}' in {raw}"),
            };
            let key = (
                cols[0].to_string(),
                cols[1].to_string(),
                cols[2].to_string(),
            );
            assert!(
                index.insert(key, rows.len()).is_none(),
                "duplicate oracle row: {raw}"
            );
            rows.push(Row {
                case: cols[0].to_string(),
                role: cols[1].to_string(),
                field: cols[2].to_string(),
                bits,
                int,
            });
        }
        assert!(!rows.is_empty(), "oracle TSV has no data rows");
        let consumed = vec![false; rows.len()];
        Self {
            rows,
            index,
            consumed,
            failures: Vec::new(),
        }
    }

    fn load() -> Self {
        Self::load_from(ORACLE_TSV)
    }

    /// Case ids starting with `prefix`, in order of first appearance.
    pub(crate) fn case_ids(&self, prefix: &str) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for r in &self.rows {
            if r.case.starts_with(prefix) && !out.contains(&r.case) {
                out.push(r.case.clone());
            }
        }
        out
    }

    fn take(&mut self, case: &str, role: &str, field: &str) -> usize {
        let key = (case.to_string(), role.to_string(), field.to_string());
        let idx = *self.index.get(&key).unwrap_or_else(|| {
            panic!("missing oracle row {case} {role} {field}")
        });
        self.consumed[idx] = true;
        idx
    }

    /// Whether a row exists (does not consume it).
    pub(crate) fn has(&self, case: &str, role: &str, field: &str) -> bool {
        self.index.contains_key(&(
            case.to_string(),
            role.to_string(),
            field.to_string(),
        ))
    }

    /// Real `in` value.
    pub(crate) fn input(&mut self, case: &str, field: &str) -> f64 {
        let idx = self.take(case, "in", field);
        f64::from_bits(
            self.rows[idx]
                .bits
                .unwrap_or_else(|| panic!("{case} {field} is not a real")),
        )
    }

    /// Integer `in` value.
    pub(crate) fn input_int(&mut self, case: &str, field: &str) -> i64 {
        let idx = self.take(case, "in", field);
        self.rows[idx]
            .int
            .unwrap_or_else(|| panic!("{case} {field} is not an integer"))
    }

    /// Real `out` value as stored (consumes the row without comparing).
    #[allow(dead_code)]
    pub(crate) fn expected(&mut self, case: &str, field: &str) -> f64 {
        let idx = self.take(case, "out", field);
        f64::from_bits(
            self.rows[idx]
                .bits
                .unwrap_or_else(|| panic!("{case} {field} is not a real")),
        )
    }

    /// Compare a bit pattern with a real `out` row bit for bit.
    pub(crate) fn check_bits(
        &mut self,
        case: &str,
        field: &str,
        got_bits: u64,
    ) {
        let idx = self.take(case, "out", field);
        let want = self.rows[idx]
            .bits
            .unwrap_or_else(|| panic!("{case} {field} is not a real"));
        if got_bits != want {
            self.failures.push(format!(
                "{case} {field}: got {:e} ({got_bits:#018x}) want {:e} ({want:#018x})",
                f64::from_bits(got_bits),
                f64::from_bits(want)
            ));
        }
    }

    /// Compare a real `out` row bit for bit.
    pub(crate) fn check(&mut self, case: &str, field: &str, got: f64) {
        self.check_bits(case, field, got.to_bits());
    }

    /// Compare an integer `out` row.
    pub(crate) fn check_int(&mut self, case: &str, field: &str, got: i64) {
        let idx = self.take(case, "out", field);
        let want = self.rows[idx]
            .int
            .unwrap_or_else(|| panic!("{case} {field} is not an integer"));
        if got != want {
            self.failures
                .push(format!("{case} {field}: got {got} want {want}"));
        }
    }

    /// Compare a real `out` row when it exists; returns whether it did.
    pub(crate) fn check_opt(
        &mut self,
        case: &str,
        field: &str,
        got: f64,
    ) -> bool {
        if self.has(case, "out", field) {
            self.check(case, field, got);
            true
        } else {
            false
        }
    }

    fn assert_no_failures(&self) {
        let n_fail = self.failures.len();
        let mut report = String::new();
        for f in self.failures.iter().take(MAX_REPORTED_FAILURES) {
            report.push_str(f);
            report.push('\n');
        }
        assert!(
            n_fail == 0,
            "{n_fail} of {} oracle rows differ from MESA 26.4.1:\n{report}",
            self.rows.len()
        );
    }

    pub(crate) fn finish_slice(self) {
        self.assert_no_failures();
    }

    fn finish(self) {
        let unconsumed: Vec<String> = self
            .rows
            .iter()
            .zip(&self.consumed)
            .filter(|(_, c)| !**c)
            .map(|(r, _)| format!("{} {} {}", r.case, r.role, r.field))
            .collect();
        self.assert_no_failures();
        assert!(
            unconsumed.is_empty(),
            "{} of {} oracle rows were not consumed, first: {:?}",
            unconsumed.len(),
            self.rows.len(),
            &unconsumed[..unconsumed.len().min(20)]
        );
    }
}

#[test]
fn star_rsp_r2_rows_match_mesa_26_4_1_at_zero_ulp() {
    let mut o = Oracle::load();
    kernels::run(&mut o);
    misc::run(&mut o);
    pulse_utils::run(&mut o);
    step_eqns::run(&mut o);
    micro::run(&mut o);
    rsp2::run(&mut o);
    pulse::run(&mut o);
    o.finish();
}
