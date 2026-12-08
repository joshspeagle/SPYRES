// SPDX-License-Identifier: LGPL-3.0-or-later
//! Shared reader for the MESA `26.4.1` `interp_2d/test/test_output`
//! `exact_tested_values.tsv` exact-bits table used by the exact oracle tests.

use std::path::{Path, PathBuf};

use spyres_utils::{require_zero_skips_enabled, resolve_spyres_data_dir};

#[derive(Debug, Clone)]
pub(crate) struct HexRow {
    pub(crate) src_loc: String,
    pub(crate) label: String,
    #[allow(dead_code)]
    pub(crate) kind: String,
    pub(crate) raw_bits: u64,
}

fn parse_hex_bits(raw: &str) -> u64 {
    let trimmed = raw
        .trim()
        .strip_prefix("0x")
        .or_else(|| raw.trim().strip_prefix("0X"))
        .unwrap_or_else(|| {
            panic!("expected 0x-prefixed hex bits, got {raw:?}")
        });
    u64::from_str_radix(trimmed, 16)
        .unwrap_or_else(|e| panic!("invalid hex bits {raw:?}: {e}"))
}

pub(crate) fn resolve_module_hex_tsv() -> Option<PathBuf> {
    let root = std::env::var_os("SPYRES_MODULE_HEX_DIR")
        .filter(|v| !v.is_empty())
        .map_or_else(
            || {
                resolve_spyres_data_dir().parent().map_or_else(
                    || PathBuf::from(".mesa_module_hex"),
                    |p| p.join("mesa_module_hex"),
                )
            },
            PathBuf::from,
        );
    let path = root.join("interp_2d").join("exact_tested_values.tsv");
    if path.exists() {
        return Some(path);
    }
    assert!(
        !require_zero_skips_enabled(),
        "missing required MESA 26.4.1 module-hex file `{}` (set \
         SPYRES_MODULE_HEX_DIR, run `spyres data fetch \
         --include-module-hex`, or set SPYRES_REQUIRE_ZERO_SKIPS=0 locally)",
        path.display()
    );
    eprintln!(
        "NOT RUN (SPYRES_REQUIRE_ZERO_SKIPS opted out): missing {}; the \
         calling test checks nothing",
        path.display()
    );
    None
}

pub(crate) fn load_module_hex_rows(path: &Path) -> Vec<HexRow> {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    let mut rows = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with('#')
            || trimmed.starts_with("record_idx\t")
        {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        assert_eq!(cols.len(), 8, "expected 8 columns in TSV line: {line:?}");
        rows.push(HexRow {
            src_loc: cols[2].trim().to_string(),
            label: cols[3].trim().to_string(),
            kind: cols[4].trim().to_string(),
            raw_bits: parse_hex_bits(cols[7]),
        });
    }
    rows
}
