// SPDX-License-Identifier: GPL-3.0-or-later
//! Keys a run's persisted rate-table cache (#1656) on the `rates_data`
//! bundle (its `archive_sha256` in `bundles.toml`) and a hash of the source
//! that generates raw rate tables, so tables written from other data or by
//! a different build are never read.

use std::fs;
use std::path::{Path, PathBuf};

const BUNDLES_TOML: &str = "../../src/spyres/data/bundles.toml";

/// `archive_sha256` of the `rates_data` bundle.
fn rates_data_sha256() -> String {
    let text = fs::read_to_string(BUNDLES_TOML).unwrap_or_default();
    let mut in_rates = false;
    for line in text.lines() {
        let line = line.trim();
        if line == "[[bundles]]" {
            in_rates = false;
        } else if line == "name = \"rates_data\"" {
            in_rates = true;
        } else if in_rates {
            if let Some(v) = line.strip_prefix("archive_sha256 = ") {
                return v.trim_matches('"').to_string();
            }
        }
    }
    panic!("no rates_data archive_sha256 in {BUNDLES_TOML}");
}

const SOURCES: &[&str] = &[
    "../spyres-rates/src",
    "../spyres-math/src",
    "../spyres-crlibm-sys/src",
    "../spyres-crlibm-sys/csrc",
    "src/rate_cache.rs",
    "src/run_state.rs",
];

fn collect(path: &Path, out: &mut Vec<PathBuf>) {
    if path.is_dir() {
        if let Ok(rd) = fs::read_dir(path) {
            for e in rd.flatten() {
                collect(&e.path(), out);
            }
        }
    } else if path.is_file() {
        out.push(path.to_path_buf());
    }
}

fn main() {
    let mut files = Vec::new();
    for s in SOURCES {
        println!("cargo:rerun-if-changed={s}");
        collect(Path::new(s), &mut files);
    }
    files.sort();
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    let mut eat = |bytes: &[u8]| {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for f in &files {
        eat(f.to_string_lossy().as_bytes());
        eat(&[0]);
        eat(&fs::read(f).unwrap_or_default());
        eat(&[0]);
    }
    println!("cargo:rerun-if-changed={BUNDLES_TOML}");
    println!(
        "cargo:rustc-env=SPYRES_RATES_DATA_SHA256={}",
        rates_data_sha256()
    );
    println!("cargo:rustc-env=SPYRES_RATE_TABLE_SOURCE_HASH={h:016x}");
}
