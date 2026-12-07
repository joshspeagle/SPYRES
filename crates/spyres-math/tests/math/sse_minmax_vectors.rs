// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit checks of `spyres_math::{f_max_mesa, f_min_mesa, f_add_mesa}`
//! against the results of the SSE2 instructions `MAXSD`, `MINSD` and `ADDSD`
//! executed on `x86_64` over every ordered pair of 18 edge values (`#1301`).
//!
//! The semantics are those of the Intel 64 and IA-32 Architectures Software
//! Developer's Manual, Vol. 2: `MAXSD` and `MINSD` return the second (source)
//! operand if either operand is a NaN or both are zeros of either sign, and
//! forward a source `SNaN` unchanged; Vol. 1, section 4.8.3.5: `ADDSD` returns
//! the first-operand NaN, else the second, quieted. The expected values are in
//! `tests/data/sse/sse_minmax_vectors.txt`, written by
//! `tests/data/sse/gen_sse_minmax_vectors.c` through `_mm_max_sd`, `_mm_min_sd`
//! and `_mm_add_sd`, so these tests do not execute SSE instructions and run
//! unchanged on `aarch64`.

use std::fs;
use std::path::PathBuf;

use spyres_math::{f_add_mesa, f_max_mesa, f_min_mesa};

#[test]
fn test_sse_helpers_match_executed_maxsd_minsd_addsd_on_all_edge_pairs() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/sse/sse_minmax_vectors.txt");
    let raw = fs::read_to_string(path).expect("read sse_minmax_vectors.txt");
    let mut rows = 0;
    let mut bad = Vec::new();
    for line in raw.lines().filter(|l| !l.starts_with('#')) {
        let f: Vec<&str> = line.split_whitespace().collect();
        let hex = |s: &str| u64::from_str_radix(s, 16).expect("hex");
        let (dst, src, want) = (hex(f[1]), hex(f[2]), hex(f[3]));
        let (d, s) = (f64::from_bits(dst), f64::from_bits(src));
        let got = match f[0] {
            "maxsd" => f_max_mesa(d, s),
            "minsd" => f_min_mesa(d, s),
            "addsd" => f_add_mesa(d, s),
            other => panic!("unknown op {other}"),
        }
        .to_bits();
        if got != want {
            bad.push(format!(
                "{} {dst:016X} {src:016X}: want {want:016X} got {got:016X}",
                f[0]
            ));
        }
        rows += 1;
    }
    assert_eq!(rows, 18 * 18 * 3);
    assert!(bad.is_empty(), "{bad:?}");
}
