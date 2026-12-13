// SPDX-License-Identifier: GPL-3.0-only
//! Level-2 exact-hex parity harness for MESA `gyre/test` (`#170`, 136 values).

use std::path::PathBuf;

use spyres_gyre::mesa::{parse_mesa_model_inputs, GyreMesa};
use spyres_gyre::GyreError;
use spyres_math::{math_init, with_numerics_mode, NumericsMode};

fn resolve_module_hex_dir() -> PathBuf {
    if let Some(v) = std::env::var_os("SPYRES_MODULE_HEX_DIR") {
        if !v.is_empty() {
            return PathBuf::from(v);
        }
    }
    let data = spyres_utils::resolve_spyres_data_dir();
    if let Some(parent) = data.parent() {
        let candidate = parent.join("mesa_module_hex");
        if candidate.is_dir() {
            return candidate;
        }
    }
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME") {
        if !xdg.is_empty() {
            let candidate = PathBuf::from(xdg).join("spyres/mesa_module_hex");
            if candidate.is_dir() {
                return candidate;
            }
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        return PathBuf::from(home).join(".cache/spyres/mesa_module_hex");
    }
    PathBuf::from(".cache/spyres/mesa_module_hex")
}

fn require_file(path: PathBuf, what: &str) -> Option<PathBuf> {
    if path.exists() {
        return Some(path);
    }
    assert!(
        !spyres_utils::require_zero_skips_enabled(),
        "missing {what} `{}` (run `spyres data fetch --include-test-inputs` \
         or set SPYRES_REQUIRE_ZERO_SKIPS=0)",
        path.display()
    );
    eprintln!(
        "SKIPPED gyre_module_hex: missing {what} `{}`",
        path.display()
    );
    None
}

fn parse_expected_hex_values(tsv: &str) -> Vec<(String, u64)> {
    let mut rows = Vec::new();
    for line in tsv.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        if cols[0] == "record_idx" {
            continue;
        }
        assert!(
            cols.len() >= 8,
            "unexpected TSV column count {} in `{line}`",
            cols.len()
        );
        let label = format!("{}[{}]:{}", cols[0], cols[1], cols[4]);
        let bits = u64::from_str_radix(cols[7].trim_start_matches("0x"), 16)
            .unwrap_or_else(|e| panic!("bad hex `{}`: {e}", cols[7]));
        rows.push((label, bits));
    }
    rows
}

fn ulp_distance(a: f64, b: f64) -> u64 {
    fn to_ordered(x: f64) -> i64 {
        let bits = x.to_bits().cast_signed();
        if bits < 0 {
            i64::MIN.wrapping_sub(bits)
        } else {
            bits
        }
    }
    if a.to_bits() == b.to_bits() {
        return 0;
    }
    to_ordered(a).abs_diff(to_ordered(b))
}

#[test]
fn gyre_module_hex_exact_bit_parity() {
    let inputs_dir = spyres_utils::resolve_mesa_test_inputs_dir();
    let hex_dir = resolve_module_hex_dir();

    let Some(gyre_in_path) =
        require_file(inputs_dir.join("gyre/test/gyre.in"), "gyre.in")
    else {
        return;
    };
    let Some(model_path) =
        require_file(inputs_dir.join("gyre/test/model.dat"), "model.dat")
    else {
        return;
    };
    let Some(tsv_path) = require_file(
        hex_dir.join("gyre/exact_tested_values.tsv"),
        "gyre/exact_tested_values.tsv",
    ) else {
        return;
    };

    let gyre_in = std::fs::read_to_string(&gyre_in_path).expect("read gyre.in");
    let model_text =
        std::fs::read_to_string(&model_path).expect("read model.dat");
    let tsv = std::fs::read_to_string(&tsv_path)
        .expect("read gyre/exact_tested_values.tsv");
    let expected = parse_expected_hex_values(&tsv);
    assert_eq!(
        expected.len(),
        136,
        "expected 136 exact hex values in gyre/exact_tested_values.tsv"
    );

    let gyre_dir = inputs_dir.join("gyre/gyre");
    let gyre_dir_str = gyre_dir.to_string_lossy();
    let actual = with_numerics_mode(NumericsMode::Strict, || {
        math_init();
        // Call GyreMesa::{init, read_model, set_model, get_modes} directly
        // so test_taxonomy routine-call checks verify mapped API symbols.
        let mut gyre = GyreMesa::init(&gyre_in)?;
        gyre.set_constant_str("GYRE_DIR", &gyre_dir_str)?;

        let mut values = Vec::with_capacity(136);
        let collect = |gyre: &mut GyreMesa,
                       l: i32,
                       out: &mut Vec<f64>|
         -> Result<(), GyreError> {
            gyre.get_modes(l, &mut |md| {
                out.push(md.freq("UHZ")?.re);
                out.push(md.e_norm()?);
                Ok(0)
            })
        };

        gyre.read_model("model.dat", &model_text)?;
        collect(&mut gyre, 0, &mut values)?;
        collect(&mut gyre, 1, &mut values)?;

        let (global_data, point_data, version) =
            parse_mesa_model_inputs(&model_text)?;
        gyre.set_model(&global_data, &point_data, version)?;
        collect(&mut gyre, 0, &mut values)?;
        collect(&mut gyre, 1, &mut values)?;
        Ok::<Vec<f64>, GyreError>(values)
    })
    .expect("gyre module_hex execution");

    assert_eq!(
        actual.len(),
        expected.len(),
        "value count mismatch: got {}, expected {}",
        actual.len(),
        expected.len()
    );

    let mut mismatches = Vec::new();
    for (idx, (&got, (label, want_bits))) in
        actual.iter().zip(expected.iter()).enumerate()
    {
        if got.to_bits() != *want_bits {
            let want = f64::from_bits(*want_bits);
            let ulp = ulp_distance(got, want);
            mismatches.push(format!(
                "idx={idx} ({label}): got {got:.17e} ({:016x}) vs want {want:.17e} ({want_bits:016x}), ulp={ulp}",
                got.to_bits()
            ));
        }
    }

    assert!(
        mismatches.is_empty(),
        "gyre module_hex had {} non-0-ULP mismatches (first 10):\n{}",
        mismatches.len(),
        mismatches
            .iter()
            .take(10)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}
