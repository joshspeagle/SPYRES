// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit comparison of the Mombarg OP mono opacity with MESA `26.4.1`
//! (`#286`, package P2).
//!
//! The reference `benchmarks/fortran_mesa/op_mono_mombarg_kap/
//! mesa_26_4_1_mombarg_kap_reference.tsv` was written by MESA's own compiled
//! `kap_lib` routines (`call_compute_kappa_grid_mombarg`,
//! `call_compute_kappa_mombarg`) running the call sequence `calls.tsv` (see
//! the README there). This test runs the same sequence through a fresh
//! [`MombargKap`] and compares every value as a bit pattern:
//!
//! - the mixture vectors `fk(1:17)` built from the mass fractions;
//! - all 1648 entries of each opacity grid `lkap_ross_pcg`;
//! - per call: the branch taken (compute, interpolate, fast), `ierr`, `kap`,
//!   `dlnkap_dlnT`, `dlnkap_dlnRho` and `log_kap_rad_cell`.
//!
//! It needs the master grid (the `op_mono_master_grid` bundle) and holds about
//! 4.5 GB, so it is `#[ignore]`d and declared in
//! `benchmarks/history_harness/known_gaps.toml` under `#1999`. Run it with
//! `MESA_OP_MONO_MASTER_GRID=<OP_mono_master_grid_MESA_emesh.txt> cargo test
//! --release -p spyres-kap --test op_mono_mombarg_kap_286_test -- --ignored
//! --nocapture`; it fails when the variable is unset.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use spyres_chem::NuclideCatalog;
use spyres_kap::op_mono::mombarg::{
    mixture_fk, stencil_for, MombargBranch, StencilFailure, StencilRule,
};
use spyres_kap::op_mono::{load_master_grid, MombargKap, OpMonoError, NEL};
use spyres_kap::KapConfig;

const SPECIES: [&str; 10] = [
    "h1", "he3", "he4", "c12", "n14", "o16", "ne20", "mg24", "fe56", "ni58",
];

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/fortran_mesa/op_mono_mombarg_kap")
}

fn hex(s: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(s.trim(), 16).expect("hex field"))
}

struct Mix {
    zbar: f64,
    xa: [f64; 10],
}

enum Step {
    Grid(usize),
    Call {
        k: usize,
        log_t: f64,
        log_rho: f64,
        mix: usize,
    },
}

struct RefCall {
    k: usize,
    branch: char,
    ierr: i32,
    vals: [u64; 4],
}

#[derive(Default)]
struct Tally {
    calls: usize,
    identical: usize,
    values: usize,
    values_identical: usize,
}

#[test]
#[ignore = "#1999: needs the op_mono_master_grid bundle (MESA_OP_MONO_MASTER_GRID) and about 4.5 GB"]
#[allow(clippy::too_many_lines)]
fn mombarg_opacity_matches_mesa_26_4_1_bit_for_bit() {
    let grid_path = std::env::var("MESA_OP_MONO_MASTER_GRID").expect(
        "set MESA_OP_MONO_MASTER_GRID to OP_mono_master_grid_MESA_emesh.txt",
    );

    // The call sequence.
    let calls_text =
        std::fs::read_to_string(data_dir().join("calls.tsv")).unwrap();
    let mut mixes: HashMap<usize, Mix> = HashMap::new();
    let mut steps = Vec::new();
    for line in calls_text.lines().filter(|l| !l.starts_with('#')) {
        let f: Vec<&str> = line.split('\t').collect();
        match f[0] {
            "mix" => {
                let mut xa = [0.0; 10];
                for (i, x) in xa.iter_mut().enumerate() {
                    *x = hex(f[3 + i]);
                }
                mixes.insert(
                    f[1].parse().unwrap(),
                    Mix {
                        zbar: hex(f[2]),
                        xa,
                    },
                );
            }
            "grid" => steps.push(Step::Grid(f[1].parse().unwrap())),
            "call" => steps.push(Step::Call {
                k: f[1].parse().unwrap(),
                log_t: hex(f[2]),
                log_rho: hex(f[3]),
                mix: f[4].parse().unwrap(),
            }),
            other => panic!("unknown calls.tsv row {other}"),
        }
    }

    // The reference.
    let ref_text = std::fs::read_to_string(
        data_dir().join("mesa_26_4_1_mombarg_kap_reference.tsv"),
    )
    .unwrap();
    let mut ref_fk: HashMap<(usize, usize), u64> = HashMap::new();
    let mut ref_grid: HashMap<(usize, usize), u64> = HashMap::new();
    let mut ref_calls: Vec<RefCall> = Vec::new();
    for line in ref_text.lines().filter(|l| !l.starts_with('#')) {
        let f: Vec<&str> = line.split('\t').collect();
        match f[0] {
            "fk" => {
                ref_fk.insert(
                    (f[1].parse().unwrap(), f[2].parse().unwrap()),
                    hex(f[3]).to_bits(),
                );
            }
            "grid" => {
                ref_grid.insert(
                    (f[1].parse().unwrap(), f[2].parse().unwrap()),
                    hex(f[3]).to_bits(),
                );
            }
            "call" => ref_calls.push(RefCall {
                k: f[2].parse().unwrap(),
                branch: f[3].chars().next().unwrap(),
                ierr: f[4].parse().unwrap(),
                vals: [
                    hex(f[5]).to_bits(),
                    hex(f[6]).to_bits(),
                    hex(f[7]).to_bits(),
                    hex(f[8]).to_bits(),
                ],
            }),
            other => panic!("unknown reference row {other}"),
        }
    }

    let catalog = NuclideCatalog::builtin_ref();
    let w: Vec<f64> = SPECIES
        .iter()
        .map(|n| catalog.get_by_name(n).unwrap().w)
        .collect();
    let fk_of = |m: &Mix| -> [f64; NEL] {
        mixture_fk(
            SPECIES
                .iter()
                .zip(&w)
                .zip(&m.xa)
                .map(|((&n, &wi), &x)| (n, wi, x)),
        )
    };

    let t0 = std::time::Instant::now();
    let grid = load_master_grid(Path::new(&grid_path)).unwrap();
    eprintln!("master grid loaded in {:.1} s", t0.elapsed().as_secs_f64());

    let state = MombargKap::new();
    let cfg = KapConfig::default();
    let (mut fk_same, mut fk_total) = (0, 0);
    let (mut grid_same, mut grid_total) = (0, 0);
    let mut tally: HashMap<char, Tally> = HashMap::new();
    let (mut ierr1_retry, mut ierr1_compute_unset, mut ierr1_total) = (0, 0, 0);
    let mut mismatches: Vec<String> = Vec::new();
    let mut n_grid = 0;
    let mut n_call = 0;
    let mut current_pcg = [0.0; NEL];
    let (mut retries, mut difficult) = (0, 0);
    let mut unset_skipped = 0;

    for step in &steps {
        match *step {
            Step::Grid(m) => {
                n_grid += 1;
                let fk = fk_of(&mixes[&m]);
                for (i, v) in fk.iter().enumerate() {
                    fk_total += 1;
                    if ref_fk[&(n_grid, i + 1)] == v.to_bits() {
                        fk_same += 1;
                    } else if mismatches.len() < 20 {
                        mismatches
                            .push(format!("fk grid {n_grid} slot {}", i + 1));
                    }
                }
                let t = std::time::Instant::now();
                state.call_compute_kappa_grid_mombarg(&grid, &fk).unwrap();
                eprintln!(
                    "grid {n_grid} computed in {:.2} s",
                    t.elapsed().as_secs_f64()
                );
                current_pcg = fk;
                let lkap = state.lkap_ross_pcg().unwrap();
                for (i, v) in lkap.iter().enumerate() {
                    grid_total += 1;
                    if ref_grid[&(n_grid, i + 1)] == v.to_bits() {
                        grid_same += 1;
                    } else if mismatches.len() < 20 {
                        mismatches.push(format!(
                            "grid {n_grid} i {}: {:016X} vs {:016X}",
                            i + 1,
                            v.to_bits(),
                            ref_grid[&(n_grid, i + 1)]
                        ));
                    }
                }
            }
            Step::Call {
                k,
                log_t,
                log_rho,
                mix,
            } => {
                let r = &ref_calls[n_call];
                n_call += 1;
                assert_eq!(r.k, k);
                let m = &mixes[&mix];
                let fk = fk_of(m);
                let out = state.call_compute_kappa_mombarg(
                    &grid, &cfg, k, &fk, log_t, log_rho, m.zbar,
                );
                let tl = tally.entry(r.branch).or_default();
                if r.ierr == 1 {
                    ierr1_total += 1;
                    // Compute-branch ierr=1 returns an explicit #906 error
                    // because the partial fk_old/cntr_old state store on
                    // failure is not ported (kap/public/kap_lib.f90:818-826).
                    // Interpolation/fast/conduction failures return Ierr(1).
                    match out {
                        Err(OpMonoError::Ierr(1, _)) => ierr1_retry += 1,
                        Err(OpMonoError::Unset(ref msg))
                            if msg.contains("#906")
                                && msg.contains(
                                    "compute_kappa returned ierr = 1",
                                ) =>
                        {
                            ierr1_compute_unset += 1;
                        }
                        other => {
                            if mismatches.len() < 20 {
                                mismatches.push(format!(
                                    "call {n_call} k {k}: MESA ierr = 1 (#906), SPYRES {other:?}"
                                ));
                            }
                        }
                    }
                    continue;
                }
                tl.calls += 1;
                let out = match out {
                    Ok(o) => o,
                    Err(e) => {
                        if mismatches.len() < 20 {
                            mismatches.push(format!(
                                "call {n_call} k {k}: MESA ierr = {}, SPYRES error {e}",
                                r.ierr
                            ));
                        }
                        continue;
                    }
                };
                let branch = match out.branch {
                    MombargBranch::Compute => 'C',
                    MombargBranch::Interpolate => 'I',
                    MombargBranch::Fast => 'F',
                };
                // Stencil diagnostics: retries and difficult points.
                let (rule, fk_used) = match out.branch {
                    MombargBranch::Fast => (StencilRule::Fast, current_pcg),
                    _ => (StencilRule::Compute, fk),
                };
                if out.branch != MombargBranch::Interpolate {
                    match stencil_for(&grid, &fk_used, rule, k, log_t, log_rho)
                    {
                        Ok(st) => {
                            if st.tries > 1 {
                                retries += 1;
                            }
                            if st.difficult_point {
                                difficult += 1;
                            }
                        }
                        Err(
                            StencilFailure::CannotFindPoints(_)
                            | StencilFailure::Unset(_),
                        ) => {}
                    }
                }
                let vals = [
                    out.kap,
                    out.dlnkap_dlnt,
                    out.dlnkap_dlnrho,
                    out.log_kap_rad_cell,
                ];
                // With `ierr = -1`, `combine_rad_with_conduction` returns at
                // the first bad value and leaves the later outputs unset
                // (kap/private/kap_eval.f90:751-781): those are not compared.
                let set = if r.ierr == -1 {
                    let kap_bad = !f64::from_bits(r.vals[0]).is_finite();
                    let rho_bad = !f64::from_bits(r.vals[2]).is_finite();
                    [true, !kap_bad && !rho_bad, !kap_bad, true]
                } else {
                    [true; 4]
                };
                let mut all = branch == r.branch && out.ierr == r.ierr;
                for ((v, rv), is_set) in vals.iter().zip(r.vals).zip(set) {
                    if !is_set {
                        unset_skipped += 1;
                        continue;
                    }
                    tl.values += 1;
                    if v.to_bits() == rv {
                        tl.values_identical += 1;
                    } else {
                        all = false;
                    }
                }
                if all {
                    tl.identical += 1;
                } else if mismatches.len() < 20 {
                    mismatches.push(format!(
                        "call {n_call} k {k} branch {branch}/{} ierr {}/{}: \
                         {:016X?} vs {:016X?}",
                        r.branch,
                        out.ierr,
                        r.ierr,
                        vals.map(f64::to_bits),
                        r.vals
                    ));
                }
            }
        }
    }

    eprintln!("fk: {fk_same}/{fk_total} bit-identical");
    eprintln!("lkap_ross_pcg: {grid_same}/{grid_total} bit-identical");
    let mut keys: Vec<char> = tally.keys().copied().collect();
    keys.sort_unstable();
    for b in keys {
        let t = &tally[&b];
        eprintln!(
            "branch {b}: {}/{} calls identical, {}/{} values bit-identical",
            t.identical, t.calls, t.values_identical, t.values
        );
    }
    eprintln!(
        "ierr = 1 (no stencil; get_kap then reads kap unset, #906): \
         {ierr1_retry} retry Ierr(1) + {ierr1_compute_unset} explicit \
         compute_kappa #906 errors = {}/{ierr1_total} both fail; stencils \
         needing a retry: {retries}; difficult points: {difficult}; outputs \
         left unset upstream (ierr = -1), not compared: {unset_skipped}",
        ierr1_retry + ierr1_compute_unset
    );
    for m in &mismatches {
        eprintln!("MISMATCH {m}");
    }
    assert_eq!(n_call, ref_calls.len());
    assert!(mismatches.is_empty(), "{} mismatches", mismatches.len());
}
