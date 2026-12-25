// SPDX-License-Identifier: GPL-3.0-or-later
//! The relocated `gyre/test` and `adipls/test` suite drivers of
//! `spyres-runner` (`#1841`) against MESA `26.4.1`'s exact outputs of the
//! same recipes in the `mesa-module-hex-v1` bundle: 136 `test_gyre.f90`
//! `freq('UHZ')` and `E_norm()` values and 92 `set-obs.d 16` frequencies and
//! inertias, each at 0 ULP (`#170`, `#171`, `#2245`).

#![forbid(unsafe_code)]

use std::path::PathBuf;

use spyres_math::{math_init, with_numerics_mode, NumericsMode};
use spyres_runner::{
    run_adipls_test_suite_from_fgong, run_gyre_test_suite_values,
};

fn module_hex_dir() -> PathBuf {
    if let Some(v) = std::env::var_os("SPYRES_MODULE_HEX_DIR") {
        if !v.is_empty() {
            return PathBuf::from(v);
        }
    }
    let data = spyres_utils::resolve_spyres_data_dir();
    if let Some(candidate) = data.parent().map(|p| p.join("mesa_module_hex")) {
        if candidate.is_dir() {
            return candidate;
        }
    }
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME") {
        if !xdg.is_empty() {
            return PathBuf::from(xdg).join("spyres/mesa_module_hex");
        }
    }
    std::env::var_os("HOME").map_or_else(
        || PathBuf::from(".cache/spyres/mesa_module_hex"),
        |h| PathBuf::from(h).join(".cache/spyres/mesa_module_hex"),
    )
}

fn require(path: PathBuf) -> Option<PathBuf> {
    if path.exists() {
        return Some(path);
    }
    assert!(
        !spyres_utils::require_zero_skips_enabled(),
        "missing `{}` (run `spyres data fetch --include-test-inputs`)",
        path.display()
    );
    eprintln!(
        "NOT RUN: missing {}; this test checks nothing",
        path.display()
    );
    None
}

/// `raw_bits_hex` of every row of a module's `exact_tested_values.tsv`.
fn expected_bits(module: &str) -> Option<Vec<u64>> {
    let path = require(
        module_hex_dir()
            .join(module)
            .join("exact_tested_values.tsv"),
    )?;
    let text = std::fs::read_to_string(&path).expect("read hex table");
    Some(
        text.lines()
            .skip(1)
            .filter(|l| !l.trim().is_empty())
            .map(|l| {
                let col = l.split('\t').nth(7).expect("raw_bits_hex column");
                u64::from_str_radix(col.trim_start_matches("0x"), 16)
                    .expect("hex bits")
            })
            .collect(),
    )
}

fn assert_bits(module: &str, got: &[f64], want: &[u64]) {
    assert_eq!(got.len(), want.len(), "{module}: value count");
    let bad: Vec<String> = got
        .iter()
        .zip(want)
        .enumerate()
        .filter(|(_, (g, w))| g.to_bits() != **w)
        .map(|(i, (g, w))| format!("{i}: {:016x} vs {w:016x}", g.to_bits()))
        .collect();
    assert!(bad.is_empty(), "{module}: {} differ: {:?}", bad.len(), bad);
}

#[test]
fn runner_gyre_test_suite_reproduces_all_136_mesa_values_bit_for_bit() {
    let inputs = spyres_utils::resolve_mesa_test_inputs_dir();
    let (Some(gyre_in), Some(model), Some(want)) = (
        require(inputs.join("gyre/test/gyre.in")),
        require(inputs.join("gyre/test/model.dat")),
        expected_bits("gyre"),
    ) else {
        return;
    };
    let gyre_in = std::fs::read_to_string(gyre_in).expect("read gyre.in");
    let model = std::fs::read_to_string(model).expect("read model.dat");
    let gyre_dir = inputs.join("gyre/gyre").to_string_lossy().into_owned();
    let got = with_numerics_mode(NumericsMode::Strict, || {
        math_init();
        run_gyre_test_suite_values(&gyre_in, &model, &gyre_dir)
    })
    .expect("gyre test suite runs");
    assert_eq!(want.len(), 136);
    assert_bits("gyre", &got, &want);
}

#[test]
fn runner_adipls_test_suite_reproduces_all_92_mesa_values_bit_for_bit() {
    let inputs = spyres_utils::resolve_mesa_test_inputs_dir();
    let (Some(fgong), Some(adipls_in), Some(want)) = (
        require(inputs.join("adipls/test/Gemma.fgong")),
        require(inputs.join("adipls/test/adipls.c.in")),
        expected_bits("adipls"),
    ) else {
        return;
    };
    let fgong = std::fs::read_to_string(fgong).expect("read Gemma.fgong");
    let adipls_in = std::fs::read_to_string(adipls_in).expect("read c.in");
    let got = with_numerics_mode(NumericsMode::Strict, || {
        math_init();
        run_adipls_test_suite_from_fgong(&fgong, &adipls_in)
    })
    .expect("adipls test suite runs");
    assert_eq!(want.len(), 92);
    assert_bits("adipls", &got, &want);
}

#[test]
fn runner_test_suite_drivers_return_errors_for_unreadable_inputs() {
    assert!(run_gyre_test_suite_values("not a namelist", "", "").is_err());
    assert!(run_adipls_test_suite_from_fgong("bad fgong", "").is_err());
}
