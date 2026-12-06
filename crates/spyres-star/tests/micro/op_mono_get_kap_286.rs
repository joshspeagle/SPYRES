// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit comparison of the OP mono part of `get_kap` with MESA `26.4.1`
//! for `op_mono_method = 'mombarg'` (`#286`, package P2).
//!
//! The reference `benchmarks/fortran_mesa/op_mono_mombarg_kap/
//! mesa_26_4_1_get_kap_mombarg_reference.tsv` was written by MESA's own
//! compiled `kap_support::frac_op_mono` and `kap_support::get_kap`
//! (`star/private/kap_support.f90:138-524`), with the standard opacity of
//! each call (`kap_lib::kap_get`) alongside, running the call sequence
//! `calls.tsv` (see the README there). This test runs the same sequence
//! through [`frac_op_mono`], [`get_kap_op_mono`] and [`blend_op_mono`], using
//! MESA's standard opacity from the reference, so it checks the blend
//! fraction and its partials, the `'mombarg'` branch with its `k < 2`,
//! `logT` and `ierr` rules, and the blend in $\ln\kappa$, independently of
//! `SPYRES`'s standard opacity tables.
//!
//! It uses the process-global Mombarg state, as the engine does, needs the
//! master grid (the `op_mono_master_grid` bundle) and holds about 4.5 GB, so
//! it is `#[ignore]`d and declared in `benchmarks/history_harness/
//! known_gaps.toml` under `#286`. Run it with
//! `MESA_OP_MONO_MASTER_GRID=<OP_mono_master_grid_MESA_emesh.txt> cargo test
//! --release -p spyres-star --test op_mono_get_kap_286_test -- --ignored
//! --nocapture`; it fails when the variable is unset.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use spyres_chem::NuclideCatalog;
use spyres_kap::op_mono::mombarg::mixture_fk;
use spyres_kap::op_mono::{call_load_op_master, mombarg_state};
use spyres_kap::KapConfig;
use spyres_star::controls::op_mono::OpMonoControls;
use spyres_star::controls::StarError;
use spyres_star::micro::op_mono::{
    blend_op_mono, frac_op_mono, get_kap_op_mono, species_names_and_weights,
    OpMonoCell, OpMonoKap,
};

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

struct RefCall {
    k: usize,
    beta: [u64; 3],
    ierr_std: i32,
    std: [f64; 3],
    ierr: i32,
    out: [u64; 3],
}

/// The bucket of an explicit error (DECISIONS #43), by the deferred issue
/// its message names and, for #906, the routine that returned `ierr`.
fn explicit_error_kind(msg: &str) -> &'static str {
    if msg.contains("#906") {
        if msg.contains("interpolation compute_kappa_fast") {
            "explicit error (DECISIONS #43, #906; compute_kappa_fast found no stencil)"
        } else if msg.contains("interpolation compute_kappa ") {
            "explicit error (DECISIONS #43, #906; compute_kappa found no stencil)"
        } else {
            "explicit error (DECISIONS #43, #906; other ierr)"
        }
    } else if msg.contains("#903") {
        "explicit error (DECISIONS #43, #903)"
    } else if msg.contains("#904") {
        "explicit error (DECISIONS #43, #904)"
    } else if msg.contains("#905") {
        "explicit error (DECISIONS #43, #905)"
    } else {
        "explicit error (DECISIONS #43, #286, no deferred issue)"
    }
}

#[test]
#[ignore = "#286: needs the op_mono_master_grid bundle (MESA_OP_MONO_MASTER_GRID) and about 4.5 GB"]
#[allow(clippy::too_many_lines)]
fn get_kap_mombarg_matches_mesa_26_4_1_bit_for_bit() {
    let grid_path = std::env::var("MESA_OP_MONO_MASTER_GRID").expect(
        "set MESA_OP_MONO_MASTER_GRID to OP_mono_master_grid_MESA_emesh.txt",
    );
    let calls = std::fs::read_to_string(data_dir().join("calls.tsv")).unwrap();
    let reference = std::fs::read_to_string(
        data_dir().join("mesa_26_4_1_get_kap_mombarg_reference.tsv"),
    )
    .unwrap();
    let refs: Vec<RefCall> = reference
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            RefCall {
                k: f[2].parse().unwrap(),
                beta: [hex(f[3]), hex(f[4]), hex(f[5])].map(f64::to_bits),
                ierr_std: f[6].parse().unwrap(),
                std: [hex(f[7]), hex(f[8]), hex(f[9])],
                ierr: f[10].parse().unwrap(),
                out: [hex(f[11]), hex(f[12]), hex(f[13])].map(f64::to_bits),
            }
        })
        .collect();

    let catalog = NuclideCatalog::builtin_ref();
    let chem_id: Vec<usize> = SPECIES
        .iter()
        .map(|name| catalog.get_by_name(name).unwrap().chem_id)
        .collect();
    let species = species_names_and_weights(&chem_id).unwrap();
    let controls = OpMonoControls {
        op_mono_method: String::from("mombarg"),
        high_logt_op_mono_full_off: 6.3,
        high_logt_op_mono_full_on: 5.8,
        low_logt_op_mono_full_off: -99.0,
        low_logt_op_mono_full_on: -99.0,
        ..OpMonoControls::default()
    };
    let kap_cfg = KapConfig::default();

    let grid = call_load_op_master(Path::new(&grid_path)).unwrap();

    let mut mixes: HashMap<usize, (f64, Vec<f64>)> = HashMap::new();
    let (mut n_call, mut beta_same) = (0, 0);
    let mut counts: HashMap<&str, (usize, usize)> = HashMap::new();
    let mut unset_rows: Vec<String> = Vec::new();
    let mut mismatches: Vec<String> = Vec::new();
    for line in calls.lines().filter(|l| !l.starts_with('#')) {
        let fields: Vec<&str> = line.split('\t').collect();
        match fields[0] {
            "mix" => {
                let xa = (0..10).map(|i| hex(fields[3 + i])).collect();
                mixes.insert(fields[1].parse().unwrap(), (hex(fields[2]), xa));
            }
            "grid" => {
                let (_, xa) = &mixes[&fields[1].parse::<usize>().unwrap()];
                let fk = mixture_fk(
                    species.iter().zip(xa).map(|(&(nm, w), &x)| (nm, w, x)),
                );
                mombarg_state()
                    .call_compute_kappa_grid_mombarg(&grid, &fk)
                    .unwrap();
            }
            "call" => {
                let rc = &refs[n_call];
                n_call += 1;
                let k: usize = fields[1].parse().unwrap();
                assert_eq!(k, rc.k);
                let log_t = hex(fields[2]);
                let log_rho = hex(fields[3]);
                let (zbar, xa) = &mixes[&fields[4].parse::<usize>().unwrap()];

                let beta = frac_op_mono(&controls, log_t).unwrap();
                if [beta.val, beta.d1val1, beta.d1val2].map(f64::to_bits)
                    == rc.beta
                {
                    beta_same += 1;
                } else if mismatches.len() < 20 {
                    mismatches.push(format!("call {n_call}: beta differs"));
                }

                let cell = OpMonoCell {
                    k,
                    log_rho,
                    log_t,
                    zbar: *zbar,
                    xa,
                    species: &species,
                    z_and_a: &[],
                    factors: &[],
                    use_other_kap: false,
                };
                let out = get_kap_op_mono(&controls, &kap_cfg, &cell);
                let (kind, expected): (&str, Option<[f64; 3]>) = match out {
                    Ok(OpMonoKap::Standard) => ("standard", Some(rc.std)),
                    Ok(OpMonoKap::OpMono {
                        kap,
                        dlnkap_dlnd,
                        dlnkap_dlnt,
                    }) => ("op_mono", Some([kap, dlnkap_dlnd, dlnkap_dlnt])),
                    Ok(OpMonoKap::Blend { beta, lnkap_op }) => {
                        let (kap, d_rho, d_t) = blend_op_mono(
                            beta, lnkap_op, rc.std[0], rc.std[1], rc.std[2],
                        );
                        ("blend", Some([kap, d_rho, d_t]))
                    }
                    Err(StarError::MicrophysicsError(_)) => ("ierr", None),
                    Err(StarError::InvalidInput(ref m)) => {
                        if unset_rows.len() < 10 {
                            unset_rows.push(format!(
                                "call {n_call} k {k} logT {log_t}: MESA ierr {} kap \
                                 {:016X}; SPYRES: {m}",
                                rc.ierr, rc.out[0]
                            ));
                        }
                        (explicit_error_kind(m), None)
                    }
                    Err(e) => panic!("unexpected error {e}"),
                };
                let entry = counts.entry(kind).or_default();
                entry.0 += 1;
                let ok = match (kind, expected) {
                    // A failure of the standard opacity is MESA's ierr too.
                    (_, Some(_)) if rc.ierr_std != 0 => rc.ierr != 0,
                    (_, Some(v)) => {
                        rc.ierr == 0 && v.map(f64::to_bits) == rc.out
                    }
                    ("ierr", None) => rc.ierr == 1,
                    // Where SPYRES stops on an unset kap_op (#906), MESA's
                    // -finit-real=snan makes it a NaN and get_kap returns
                    // ierr = 1. Those rows are counted as "both fail", never
                    // as identical (identical is reserved for matching values).
                    (kind, None) if kind.contains("#906") => rc.ierr == 1,
                    _ => true,
                };
                if ok {
                    entry.1 += 1;
                } else if mismatches.len() < 20 {
                    mismatches.push(format!(
                        "call {n_call} k {k} logT {log_t} logRho {log_rho} {kind}: \
                         SPYRES {expected:?}, MESA ierr {} {:016X?}",
                        rc.ierr, rc.out
                    ));
                }
            }
            other => panic!("unknown calls.tsv row {other}"),
        }
    }
    assert_eq!(n_call, refs.len());
    eprintln!(
        "frac_op_mono (val, d1val1, d1val2): {beta_same}/{n_call} bit-identical"
    );
    let mut kinds: Vec<&&str> = counts.keys().collect();
    kinds.sort();
    for kind in kinds {
        let (total, same) = counts[*kind];
        if kind.contains("#906") {
            eprintln!(
                "get_kap {kind}: {same}/{total} both fail (SPYRES explicit \
                 error, MESA ierr=1)"
            );
        } else {
            eprintln!("get_kap {kind}: {same}/{total} identical to MESA");
        }
    }
    for u in &unset_rows {
        eprintln!("UNSET {u}");
    }
    for m in &mismatches {
        eprintln!("MISMATCH {m}");
    }
    assert!(mismatches.is_empty(), "{} mismatches", mismatches.len());
}
