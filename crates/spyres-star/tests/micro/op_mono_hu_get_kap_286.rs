// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit comparison of the OP mono part of `get_kap` with MESA `26.4.1`
//! for `op_mono_method = 'hu'` (`#286`, package P3).
//!
//! The reference `benchmarks/fortran_mesa/op_mono_hu_kap/
//! mesa_26_4_1_hu_kap_reference.tsv` was written by MESA's own compiled
//! `kap_support::frac_op_mono` and `kap_support::get_kap`
//! (`star/private/kap_support.f90:138-524`) on a bare `star_info` with
//! `star/radiative_levitation`'s `op_mono` controls, with the standard opacity
//! of each call (`kap_lib::kap_get`) alongside, running `calls.tsv` (see the
//! README there). This test runs the same sequence through [`frac_op_mono`],
//! [`get_kap_op_mono`] and [`blend_op_mono`], using MESA's standard opacity
//! from the reference, so it checks the `'hu'` branch, its `ierr` fallback
//! and the blend independently of `SPYRES`'s standard opacity tables.
//!
//! Where `kap_get_op_mono` fails (`findne`'s density range, `ierr = 101`),
//! MESA's `get_kap` reads the unset `kap_op`, a NaN under `-finit-real=snan`,
//! and returns `ierr = 1`; `SPYRES` returns a retry
//! ([`StarError::MicrophysicsError`]) there, and the test requires MESA's
//! `ierr = 1` on exactly those calls.
//!
//! The data are the on-demand `op_mono_op4stars` bundle, so the test is
//! `#[ignore]` and declared in `benchmarks/history_harness/known_gaps.toml`.
//! Run it with `MESA_OP_MONO_DATA_PATH=<OP4STARS_1.3/mono> cargo test
//! --release -p spyres-star --test op_mono_hu_get_kap_286_test -- --ignored
//! --nocapture`; it fails when the variable is unset. It holds about 1.3 GB.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use spyres_chem::NuclideCatalog;
use spyres_kap::op_mono::load_op_mono_data;
use spyres_kap::KapConfig;
use spyres_star::controls::op_mono::OpMonoControls;
use spyres_star::controls::StarError;
use spyres_star::micro::op_mono::{
    blend_op_mono, frac_op_mono, get_kap_op_mono, species_names_and_weights,
    species_z_and_a, OpMonoCell, OpMonoKap,
};

const SPECIES: [&str; 10] = [
    "h1", "he3", "he4", "c12", "n14", "o16", "ne20", "mg24", "fe56", "ni58",
];

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/fortran_mesa/op_mono_hu_kap")
}

fn hex(s: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(s.trim(), 16).expect("hex field"))
}

#[test]
#[ignore = "#1999: needs the on-demand op_mono_op4stars bundle (MESA_OP_MONO_DATA_PATH) and about 1.3 GB"]
#[allow(clippy::too_many_lines, clippy::many_single_char_names)]
fn get_kap_hu_matches_mesa_26_4_1_bit_for_bit() {
    let dir = std::env::var("MESA_OP_MONO_DATA_PATH").expect(
        "set MESA_OP_MONO_DATA_PATH to the OP4STARS_1.3/mono directory",
    );
    load_op_mono_data(Path::new(&dir)).expect("op_dload");
    let calls = std::fs::read_to_string(data_dir().join("calls.tsv")).unwrap();
    let reference = std::fs::read_to_string(
        data_dir().join("mesa_26_4_1_hu_kap_reference.tsv"),
    )
    .unwrap();
    let refs: Vec<Vec<String>> = reference
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| l.split('\t').map(String::from).collect())
        .collect();

    let catalog = NuclideCatalog::builtin_ref();
    let chem_id: Vec<usize> = SPECIES
        .iter()
        .map(|name| catalog.get_by_name(name).unwrap().chem_id)
        .collect();
    let species = species_names_and_weights(&chem_id).unwrap();
    let z_and_a = species_z_and_a(&chem_id).unwrap();
    let controls = OpMonoControls {
        op_mono_method: String::from("hu"),
        op_mono_data_path: dir.clone(),
        high_logt_op_mono_full_off: 6.3,
        high_logt_op_mono_full_on: 5.8,
        low_logt_op_mono_full_off: -99.0,
        low_logt_op_mono_full_on: -99.0,
        op_mono_min_x_to_include: 1e-10,
        ..OpMonoControls::default()
    };
    let kap_cfg = KapConfig::default();

    let mut mixes: HashMap<usize, (f64, Vec<f64>)> = HashMap::new();
    let (mut n_call, mut beta_same) = (0, 0);
    let mut counts: HashMap<&str, (usize, usize)> = HashMap::new();
    let mut mismatches: Vec<String> = Vec::new();
    for line in calls.lines().filter(|l| !l.starts_with('#')) {
        let f: Vec<&str> = line.split('\t').collect();
        match f[0] {
            "mix" => {
                let xa = (0..10).map(|i| hex(f[3 + i])).collect();
                mixes.insert(f[1].parse().unwrap(), (hex(f[2]), xa));
            }
            "call" => {
                let r = &refs[n_call];
                n_call += 1;
                let k: usize = f[1].parse().unwrap();
                let log_t = hex(f[2]);
                let log_rho = hex(f[3]);
                let (zbar, xa) = &mixes[&f[4].parse::<usize>().unwrap()];
                let mut factors = [1.0; 10];
                factors[8] = hex(f[5]);
                let beta_ref =
                    [hex(&r[15]), hex(&r[16]), hex(&r[17])].map(f64::to_bits);
                let ierr_std: i32 = r[18].parse().unwrap();
                let std = [hex(&r[19]), hex(&r[20]), hex(&r[21])];
                let ierr: i32 = r[22].parse().unwrap();
                let out =
                    [hex(&r[23]), hex(&r[24]), hex(&r[25])].map(f64::to_bits);

                let beta = frac_op_mono(&controls, log_t).unwrap();
                if [beta.val, beta.d1val1, beta.d1val2].map(f64::to_bits)
                    == beta_ref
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
                    z_and_a: &z_and_a,
                    factors: &factors,
                    use_other_kap: false,
                };
                let got = get_kap_op_mono(&controls, &kap_cfg, &cell);
                let (kind, expected): (&str, Option<[f64; 3]>) = match got {
                    Ok(OpMonoKap::Standard) => ("standard", Some(std)),
                    Ok(OpMonoKap::OpMono {
                        kap,
                        dlnkap_dlnd,
                        dlnkap_dlnt,
                    }) => ("op_mono", Some([kap, dlnkap_dlnd, dlnkap_dlnt])),
                    Ok(OpMonoKap::Blend { beta, lnkap_op }) => {
                        let (kap, d_rho, d_t) = blend_op_mono(
                            beta, lnkap_op, std[0], std[1], std[2],
                        );
                        ("blend", Some([kap, d_rho, d_t]))
                    }
                    Err(StarError::MicrophysicsError(ref m))
                        if m.contains("snan") =>
                    {
                        ("ierr = 1 (kap_op unset after an OP ierr)", None)
                    }
                    Err(StarError::MicrophysicsError(_)) => {
                        ("ierr (other)", None)
                    }
                    Err(e) => panic!("call {n_call}: unexpected error {e}"),
                };
                let entry = counts.entry(kind).or_default();
                entry.0 += 1;
                let ok = match expected {
                    // A failure of the standard opacity is MESA's ierr too.
                    Some(_) if ierr_std != 0 => ierr != 0,
                    Some(v) => ierr == 0 && v.map(f64::to_bits) == out,
                    None => ierr == 1,
                };
                if ok {
                    entry.1 += 1;
                } else if mismatches.len() < 20 {
                    mismatches.push(format!(
                        "call {n_call} k {k} logT {log_t} logRho {log_rho} {kind}: \
                         SPYRES {expected:?}, MESA ierr {ierr} {out:016X?}"
                    ));
                }
            }
            other => panic!("unknown calls.tsv row {other}"),
        }
    }
    assert_eq!(n_call, refs.len());
    eprintln!("frac_op_mono (val, d1val1, d1val2): {beta_same}/{n_call} bit-identical");
    let mut kinds: Vec<&&str> = counts.keys().collect();
    kinds.sort();
    for kind in kinds {
        let (total, same) = counts[*kind];
        eprintln!("get_kap {kind}: {same}/{total} identical to MESA");
    }
    for m in &mismatches {
        eprintln!("MISMATCH {m}");
    }
    assert!(mismatches.is_empty(), "{} mismatches", mismatches.len());
}
