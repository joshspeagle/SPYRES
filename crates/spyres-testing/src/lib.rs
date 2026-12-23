// SPDX-License-Identifier: GPL-3.0-or-later
//! Golden baseline parser and numerical comparison harness for `SPYRES`.
//!
//! MESA's standalone module unit-test suites (`<pkg>/test/test_output*`) emit
//! 16-digit formatted floating-point reference values (`1pe24.16`) organized
//! into section headers, key-value scalar lines, indexed multi-column records,
//! and dense numeric tables. This crate parses those files into structured
//! [`GoldenRecord`] entries and verifies elementwise relative and absolute
//! numerical parity (`<= 1e-12` relative error by default) in 100% Safe Rust.

mod compare;
mod parser;
mod scratch;
mod types;

pub use compare::{assert_golden_records_match, assert_values_match};
pub use parser::{
    extract_golden_table, is_fortran_float_token, is_integer_token,
    parse_fortran_float, parse_golden_file, parse_golden_text,
};
pub use scratch::ScratchTempDir;
pub use types::{GoldenComparisonSummary, GoldenError, GoldenRecord};
