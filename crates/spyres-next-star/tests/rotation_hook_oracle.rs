// SPDX-License-Identifier: GPL-3.0-or-later
//! The inputs the rotational stage of the mixing table forms itself
//! ([`spyres_next_star::rotation_hook`]) against MESA `26.4.1`: the
//! optical depth (`get_tau`) as an instrumented copy of the reference
//! build wrote it just before
//! `update_rotation_mixing_info`, at chosen models of
//! `star/conserve_angular_momentum` and `star/high_rot_darkening`
//! (`SPYRES_ROTMIX`, the dumps of `tests/rotation_coeffs_oracle.rs`).

use std::collections::HashMap;
use std::path::PathBuf;

use spyres_next_star::rotation_hook::{set_grads, tau_faces};

fn hex(s: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(s, 16).expect("hex"))
}

/// The `rmix_in` blocks of a cell dump: header words and columns.
type Block = (Vec<String>, HashMap<String, Vec<f64>>);

fn rmix_in(path: &std::path::Path) -> Vec<Block> {
    let text = std::fs::read_to_string(path).expect("dump");
    let mut out = Vec::new();
    let mut names: Vec<String> = Vec::new();
    let mut take = false;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("#tag ") {
            let w: Vec<String> =
                rest.split_whitespace().map(String::from).collect();
            take = w[0] == "rmix_in";
            if take {
                out.push((w, HashMap::new()));
            }
        } else if let Some(rest) = line.strip_prefix("#cols ") {
            names = rest.split_whitespace().map(String::from).collect();
        } else if line.starts_with("#prev ") {
            take = false;
        } else if take && !line.trim().is_empty() {
            let (_, cols): &mut Block = out.last_mut().expect("block");
            let w: Vec<&str> = line.split_whitespace().collect();
            for (name, v) in names.iter().skip(1).zip(&w[1..]) {
                cols.entry(name.clone()).or_default().push(hex(v));
            }
        }
    }
    out
}

fn dumps() -> Vec<PathBuf> {
    let Ok(dir) = std::env::var("SPYRES_ROTMIX") else {
        let skip =
            std::env::var("SPYRES_REQUIRE_ZERO_SKIPS").is_ok_and(|v| v == "0");
        assert!(
            skip,
            "SPYRES_ROTMIX unset: set it, or SPYRES_REQUIRE_ZERO_SKIPS=0 to skip"
        );
        println!("SKIPPED: SPYRES_ROTMIX unset");
        return Vec::new();
    };
    let mut out = Vec::new();
    for case in ["conserve_angular_momentum", "high_rot_darkening"] {
        let d = PathBuf::from(&dir).join(case).join("rotdump");
        let mut c: Vec<PathBuf> = std::fs::read_dir(&d)
            .expect("rotdump")
            .map(|e| e.expect("entry").path())
            .filter(|p| {
                p.file_name().unwrap().to_string_lossy().starts_with('c')
            })
            .collect();
        c.sort();
        assert!(!c.is_empty(), "{case}: no cell dumps");
        out.extend(c);
    }
    out
}

fn differing(ours: &[f64], mesa: &[f64]) -> usize {
    assert_eq!(ours.len(), mesa.len());
    ours.iter()
        .zip(mesa)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count()
}

#[test]
fn tau_from_mesas_rmid_is_mesas_bit_for_bit() {
    // The dumped `rmid` and `grad_temperature` do not follow from the
    // dumped `r`, `lnT` and `Peos` (`rmid` from `r` differs in 784 of 801
    // cells of the first call, by about 1e-12 of itself), so MESA formed
    // them on other values than those; only the sum over the dumped
    // `rmid` is checked here, and `rmid` and `set_grads` have no oracle
    // in these dumps.
    let (mut calls, mut faces, mut bad) = (0, 0, 0);
    for path in dumps() {
        for (_, c) in rmix_in(&path) {
            let col = |n: &str| &c[n][..];
            let tau = tau_faces(
                col("rmid"),
                col("dm"),
                col("opacity"),
                col("tau")[0],
            )
            .expect("tau");
            bad += differing(&tau, col("tau"));
            calls += 1;
            faces += tau.len();
        }
    }
    println!("{calls} calls, {faces} faces: {bad} differ");
    assert_eq!(bad, 0);
}

/// MESA's in-place `smooth`, written out for the test.
fn smoothed(v: [f64; 4]) -> [f64; 4] {
    let mut d = v;
    d[0] = (3.0 * d[0] + d[1]) / 4.0;
    d[1] = (d[0] + 2.0 * d[1] + d[2]) / 4.0;
    d[2] = (d[1] + 2.0 * d[2] + d[3]) / 4.0;
    d[3] = (d[2] + 3.0 * d[3]) / 4.0;
    d
}

#[test]
fn grads_are_zero_where_smoothed_pressure_does_not_fall_outward() {
    // dlnP = [-2, -2, 3, -4] smooths to [-2, -0.75, 0.3125, -2.921875]:
    // face 2 takes 0 before the final smoothing.
    let ln_p = [1.0, 3.0, 0.0, 4.0];
    let ln_d = [0.0, 0.5, 1.25, 1.5];
    let ln_t = [0.0, 0.25, 0.5, 0.75];
    let dlnp = smoothed([-2.0, -2.0, 3.0, -4.0]);
    assert!(dlnp[2] > 0.0 && dlnp[1] < 0.0 && dlnp[3] < 0.0);
    let dlnd = smoothed([-0.5, -0.5, -0.75, -0.25]);
    let dlnt = smoothed([-0.25; 4]);
    let mut gd = [0.0; 4];
    let mut gt = [0.0; 4];
    for k in [1, 3] {
        gd[k] = dlnd[k] / dlnp[k];
        gt[k] = dlnt[k] / dlnp[k];
    }
    let (got_d, got_t) = set_grads(&ln_p, &ln_d, &ln_t);
    for (g, w) in got_d.iter().zip(smoothed(gd)) {
        assert_eq!(g.to_bits(), w.to_bits());
    }
    for (g, w) in got_t.iter().zip(smoothed(gt)) {
        assert_eq!(g.to_bits(), w.to_bits());
    }
}
