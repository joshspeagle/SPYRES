// SPDX-License-Identifier: GPL-3.0-or-later
//! Level-2 exact-hex parity harness for MESA `adipls/test` (`#171`, 92 values).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use spyres_adipls::adipls_setobs::{
    read_agsm_set_obs_icase6, FGONG_AMDL_STANDALONE_CGRAV,
};
use spyres_adipls::model::{fgong_amdl_standalone, FgongModel};
use spyres_adipls::parser::prune_adipls_c_in;
use spyres_adipls::{run_adipls_program, AdiplsError};
use spyres_math::{math_init, with_numerics_mode, NumericsMode};

struct ScratchTempDir {
    path: PathBuf,
}

impl ScratchTempDir {
    fn new(prefix: &str) -> Result<Self, AdiplsError> {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "{prefix}_{}_{}",
            std::process::id(),
            id
        ));
        if path.exists() {
            let _ = std::fs::remove_dir_all(&path);
        }
        std::fs::create_dir_all(&path).map_err(|e| AdiplsError::Io {
            path: Some(path.display().to_string()),
            message: e.to_string(),
        })?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ScratchTempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn prepare_adipls_test_dir_from_fgong(
    fgong_raw: &str,
    adipls_in_raw: &str,
) -> Result<(ScratchTempDir, String), AdiplsError> {
    let fgong = FgongModel::from_fgong_str(fgong_raw)?;
    let amdl = fgong_amdl_standalone(FGONG_AMDL_STANDALONE_CGRAV, &fgong)?;
    let amdl_bytes = amdl.to_unformatted_bytes()?;
    let pruned_in = prune_adipls_c_in(adipls_in_raw);

    let tmp = ScratchTempDir::new("spyres_adipls_hex")?;
    let amdl_path = tmp.path().join("amdl.mesa");
    std::fs::write(&amdl_path, amdl_bytes).map_err(|e| AdiplsError::Io {
        path: Some(amdl_path.display().to_string()),
        message: e.to_string(),
    })?;
    Ok((tmp, pruned_in))
}

fn read_adipls_test_dir_set_obs(dir: &Path) -> Result<Vec<f64>, AdiplsError> {
    let agsm_path = dir.join("agsm.mesa");
    let agsm_bytes =
        std::fs::read(&agsm_path).map_err(|e| AdiplsError::Io {
            path: Some(agsm_path.display().to_string()),
            message: e.to_string(),
        })?;
    let modes = read_agsm_set_obs_icase6(&agsm_bytes)?;
    let mut flat = Vec::with_capacity(modes.len() * 2);
    for m in modes {
        flat.push(m.frq_uhz);
        flat.push(m.ekin);
    }
    Ok(flat)
}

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
        "SKIPPED adipls_module_hex: missing {what} `{}`",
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
fn adipls_module_hex_exact_bit_parity() {
    let inputs_dir = spyres_utils::resolve_mesa_test_inputs_dir();
    let hex_dir = resolve_module_hex_dir();

    let Some(fgong_path) =
        require_file(inputs_dir.join("adipls/test/Gemma.fgong"), "Gemma.fgong")
    else {
        return;
    };
    let Some(in_path) =
        require_file(inputs_dir.join("adipls/test/adipls.c.in"), "adipls.c.in")
    else {
        return;
    };
    let Some(tsv_path) = require_file(
        hex_dir.join("adipls/exact_tested_values.tsv"),
        "adipls/exact_tested_values.tsv",
    ) else {
        return;
    };

    let fgong_raw =
        std::fs::read_to_string(&fgong_path).expect("read Gemma.fgong");
    let adipls_in_raw =
        std::fs::read_to_string(&in_path).expect("read adipls.c.in");
    let tsv = std::fs::read_to_string(&tsv_path)
        .expect("read adipls/exact_tested_values.tsv");
    let expected = parse_expected_hex_values(&tsv);
    assert_eq!(
        expected.len(),
        92,
        "expected 92 exact hex values in adipls/exact_tested_values.tsv"
    );

    let actual = with_numerics_mode(NumericsMode::Strict, || {
        math_init();
        // Call run_adipls_program directly so test_taxonomy routine-call
        // checks verify the mapped API symbol.
        let (tmp, pruned_in) =
            prepare_adipls_test_dir_from_fgong(&fgong_raw, &adipls_in_raw)?;
        let ierr = run_adipls_program(
            &pruned_in,
            tmp.path().to_path_buf(),
            Some("stdout.txt"),
        )?;
        assert!(ierr == 0 || ierr == -1, "unexpected ierr={ierr}");
        read_adipls_test_dir_set_obs(tmp.path())
    })
    .expect("adipls module_hex execution");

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
        "adipls module_hex had {} non-0-ULP mismatches (first 10):\n{}",
        mismatches.len(),
        mismatches
            .iter()
            .take(10)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}
