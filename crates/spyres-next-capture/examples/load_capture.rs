// SPDX-License-Identifier: GPL-3.0-or-later
//! Loads every snapshot of a `spyres-capture/1` directory into the new
//! engine's types and prints a one-line summary per snapshot.
//!
//! Usage: `cargo run --example load_capture -p spyres-next-capture -- <dir>`
//!
//! Checks that each state, residual and captured Jacobian loads and holds
//! only finite values (`#2219`).

#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::process::ExitCode;

use spyres_next_capture::Capture;

fn all_finite(v: &[f64]) -> bool {
    v.iter().all(|x| x.is_finite())
}

fn main() -> ExitCode {
    let Some(dir) = std::env::args().nth(1).map(PathBuf::from) else {
        eprintln!("usage: load_capture <capture-dir>");
        return ExitCode::from(2);
    };
    let cap = match Capture::open(&dir) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("open failed: {e}");
            return ExitCode::from(1);
        }
    };
    let mut bad = 0usize;
    let mut scalar_only = 0usize;
    for e in &cap.manifest.snapshots {
        if !e.quantities.iter().any(|q| q == "start_state") {
            scalar_only += 1;
            continue;
        }
        let result = (|| -> Result<String, String> {
            let snap = cap
                .snapshot(e.star, e.model, e.call)
                .map_err(|x| x.to_string())?;
            let state = snap.state().map_err(|x| x.to_string())?;
            let layout = snap.layout(|n| n).map_err(|x| x.to_string())?;
            let resid = snap.residual(&layout).map_err(|x| x.to_string())?;
            let mut finite = all_finite(&state.ln_rho)
                && all_finite(&state.ln_t)
                && all_finite(&resid);
            let mut jacs = 0usize;
            for &it in &e.jacobian_iterations {
                let j =
                    snap.jacobian(&layout, it).map_err(|x| x.to_string())?;
                finite &= all_finite(&j.diag) && all_finite(&j.upper);
                jacs += 1;
            }
            if !finite {
                return Err("non-finite values".to_owned());
            }
            Ok(format!(
                "nz {} unknowns {} jacobians {jacs}",
                state.n_zones(),
                resid.len()
            ))
        })();
        match result {
            Ok(s) => println!(
                "star {} model {} call {}: {s}",
                e.star, e.model, e.call
            ),
            Err(err) => {
                bad += 1;
                println!(
                    "star {} model {} call {}: FAILED {err}",
                    e.star, e.model, e.call
                );
            }
        }
    }
    println!(
        "{} snapshots ({scalar_only} scalar-only, skipped), {bad} failed",
        cap.manifest.snapshots.len()
    );
    if bad == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}
