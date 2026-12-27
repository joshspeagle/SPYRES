// SPDX-License-Identifier: GPL-3.0-or-later
//! The transport of angular momentum ([`spyres_next_star::omega_mix`])
//! against MESA `26.4.1` itself: an instrumented copy of the reference
//! build wrote, in exact hexadecimal, the inputs of `solve_omega_mix`
//! after its coefficients were formed and its output, at chosen models of
//! `star/conserve_angular_momentum` and `star/high_rot_darkening`, each
//! run's history and final model byte-equal to the stored reference run.
//! `SPYRES_ROTDUMP` names the directory holding
//! `<case>/rotdump/mNNNNNN.txt`, each file a sequence of `omix_sig`,
//! `omix_out` block pairs, one pair per call.

use std::path::PathBuf;

use spyres_next_star::omega_mix::mix_omega;

const COLS: &[&str] = &[
    "k",
    "m",
    "dm",
    "dm_bar",
    "lnR",
    "r",
    "j_rot",
    "omega",
    "i_rot",
    "w_roche",
    "fp",
    "ft",
    "am_nu_rot",
    "am_nu_omega",
    "am_nu_j",
    "am_sig_omega",
    "am_sig_j",
    "D_mix",
    "D_omega",
    "D_ST",
    "nu_ST",
    "D_SH",
    "D_SSI",
    "D_ES",
    "D_GSF",
    "D_DSI",
    "extra_jdot",
    "extra_omegadot",
];

/// One dump block: its tag, the call's `dt`, and the columns.
struct Block {
    tag: String,
    dt_arg: f64,
    cols: Vec<Vec<f64>>,
}

impl Block {
    fn col(&self, name: &str) -> &[f64] {
        let i = COLS.iter().position(|c| *c == name).expect("column");
        &self.cols[i]
    }
}

fn hex(s: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(s, 16).expect("hex"))
}

fn read(path: &std::path::Path) -> Vec<Block> {
    let text = std::fs::read_to_string(path).expect("dump");
    let mut out: Vec<Block> = Vec::new();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("#tag ") {
            let t: Vec<&str> = rest.split_whitespace().collect();
            out.push(Block {
                tag: t[0].to_owned(),
                dt_arg: hex(t[4]),
                cols: vec![Vec::new(); COLS.len()],
            });
        } else if !line.starts_with('#') {
            let b = out.last_mut().expect("block");
            for (i, v) in line.split_whitespace().enumerate() {
                b.cols[i].push(if i == 0 {
                    v.parse::<f64>().expect("k")
                } else {
                    hex(v)
                });
            }
        }
    }
    out
}

fn dump_dir() -> Option<PathBuf> {
    if let Ok(d) = std::env::var("SPYRES_ROTDUMP") {
        return Some(d.into());
    }
    let skip =
        std::env::var("SPYRES_REQUIRE_ZERO_SKIPS").is_ok_and(|v| v == "0");
    assert!(
        skip,
        "SPYRES_ROTDUMP unset: set it, or SPYRES_REQUIRE_ZERO_SKIPS=0 to skip"
    );
    println!("SKIPPED: SPYRES_ROTDUMP unset");
    None
}

/// One call's comparison with MESA.
struct Call {
    /// Faces whose `omega` differs from MESA's in any bit.
    words: usize,
    /// Largest relative difference of `omega` from MESA's.
    diff: f64,
    /// Relative change of the total here and in MESA.
    dj: f64,
    dj_mesa: f64,
    nz: usize,
}

/// Each call from MESA's own coefficients: `(max relative difference of
/// omega from MESA's, relative change of the total, faces)` per call.
fn calls(case: &str) -> Vec<(String, Call)> {
    let Some(dir) = dump_dir() else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> =
        std::fs::read_dir(dir.join(case).join("rotdump"))
            .expect("rotdump")
            .map(|e| e.expect("entry").path())
            .collect();
    files.sort();
    assert!(!files.is_empty(), "{case}: no dumps");
    let mut out = Vec::new();
    for f in files {
        let blocks = read(&f);
        let mut n = 0;
        for (a, b) in blocks.iter().zip(blocks.iter().skip(1)) {
            if a.tag != "omix_sig" || b.tag != "omix_out" {
                continue;
            }
            n += 1;
            let got = mix_omega(
                a.col("omega"),
                a.col("i_rot"),
                a.col("dm"),
                a.col("am_sig_omega"),
                a.col("am_sig_j"),
                a.dt_arg,
            )
            .expect("mix");
            let want = b.col("omega");
            let words = got
                .omega
                .iter()
                .zip(want)
                .filter(|(g, w)| g.to_bits() != w.to_bits())
                .count();
            let diff = got
                .omega
                .iter()
                .zip(want)
                .filter(|(_, w)| **w != 0.0)
                .map(|(g, w)| ((g - w) / w).abs())
                .fold(0.0, f64::max);
            let dmb = a.col("dm_bar");
            let total = |j: &[f64]| -> f64 {
                dmb.iter().zip(j).map(|(m, j)| m * j).sum()
            };
            let j0 = total(a.col("j_rot"));
            // A star not yet spinning (`omega = 0`) must stay so exactly.
            let dj = if j0 == 0.0 {
                total(&got.j_rot)
            } else {
                (total(&got.j_rot) - j0) / j0
            };
            let dj_mesa = if j0 == 0.0 {
                total(b.col("j_rot"))
            } else {
                (total(b.col("j_rot")) - j0) / j0
            };
            out.push((
                format!(
                    "{} call {n}",
                    f.file_name().unwrap().to_string_lossy()
                ),
                Call {
                    words,
                    diff,
                    dj,
                    dj_mesa,
                    nz: want.len(),
                },
            ));
        }
    }
    out
}

fn check(case: &str) {
    let c = calls(case);
    let (mut worst, mut words) = (0.0_f64, 0_usize);
    for (what, k) in &c {
        println!(
            "{case} {what}: {} of {} faces differ, max rel d omega {:.3e}, \
             rel dJ {:.3e} (MESA {:.3e})",
            k.words, k.nz, k.diff, k.dj, k.dj_mesa
        );
        worst = worst.max(k.diff);
        words += k.words;
    }
    assert_eq!(words, 0, "{case}: omega differs from MESA's");
    println!(
        "{case}: {} calls, {words} faces differ, worst max rel d omega \
         {worst:.3e}",
        c.len()
    );
}

#[test]
fn every_transport_call_of_conserve_angular_momentum_gives_mesas_omega_bit_for_bit(
) {
    check("conserve_angular_momentum");
}

#[test]
fn every_transport_call_of_high_rot_darkening_gives_mesas_omega_bit_for_bit() {
    check("high_rot_darkening");
}
