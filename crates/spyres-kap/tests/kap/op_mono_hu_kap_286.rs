// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit check of the `'hu'` OP monochromatic opacity against MESA
//! `26.4.1`'s own compiled routines (`#286`, package P3).
//!
//! The reference `benchmarks/fortran_mesa/op_mono_hu_kap/
//! mesa_26_4_1_hu_kap_reference.tsv` was written by `gen_hu_kap_oracle.f90`,
//! which runs the call sequence `calls.tsv` (cells of
//! `star/radiative_levitation`'s `sdb.mod`, the points its MESA run reported
//! out of the OP density range, and seeded random points) through
//! `kap_lib::get_op_mono_args`, `kap_lib::op_mono_get_kap` and
//! `kap_lib::kap_get_op_mono`. This test runs the same sequence through
//! [`get_op_mono_args`], [`op_mono_get_kap`] and [`kap_get_op_mono`] and
//! compares the element list, number fractions and factors, every `ierr`, and
//! `g1`, `gx1`, `gy1`, `kap`, `dlnkap_dlnRho`, `dlnkap_dlnT` where `ierr = 0`.
//!
//! The data are the on-demand `op_mono_op4stars` bundle, so the test is
//! `#[ignore]` and declared in `benchmarks/history_harness/known_gaps.toml`.
//! Run it with `MESA_OP_MONO_DATA_PATH=<OP4STARS_1.3/mono> cargo test
//! --release -p spyres-kap --test op_mono_hu_kap_286_test -- --ignored
//! --nocapture`; it fails when the variable is unset. It holds about 1.3 GB.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use spyres_kap::op_mono::{
    get_op_mono_args, kap_get_op_mono, load_op_mono_data, op_mono_get_kap,
    OpMonoError,
};
use spyres_kap::KapConfig;

/// `Z` and `Z_plus_N` of the species of `basic_plus_fe56_ni58`.
const Z: [i32; 10] = [1, 2, 2, 6, 7, 8, 10, 12, 26, 28];
const A: [i32; 10] = [1, 3, 4, 12, 14, 16, 20, 24, 56, 58];

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/fortran_mesa/op_mono_hu_kap")
}

fn hex(s: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(s.trim(), 16).expect("hex field"))
}

fn hex_list(s: &str) -> Vec<u64> {
    s.split(',').map(|h| hex(h).to_bits()).collect()
}

fn code(e: &OpMonoError) -> i32 {
    match e {
        OpMonoError::Ierr(c, _) => *c,
        other => panic!("not an upstream ierr: {other}"),
    }
}

#[test]
#[ignore = "#1999: needs the on-demand op_mono_op4stars bundle (MESA_OP_MONO_DATA_PATH) and about 1.3 GB"]
#[allow(clippy::too_many_lines, clippy::many_single_char_names)]
fn hu_kap_matches_mesa_26_4_1_bit_for_bit() {
    let dir = std::env::var("MESA_OP_MONO_DATA_PATH").expect(
        "set MESA_OP_MONO_DATA_PATH to the OP4STARS_1.3/mono directory",
    );
    let data = load_op_mono_data(Path::new(&dir)).expect("op_dload");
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
    let cfg = KapConfig::default();

    let mut mixes: HashMap<usize, (f64, Vec<f64>)> = HashMap::new();
    let mut n_call = 0;
    let (mut args_same, mut op_same, mut kgo_same) = (0, 0, 0);
    let mut op_codes: HashMap<i32, (usize, usize)> = HashMap::new();
    let mut kgo_codes: HashMap<i32, (usize, usize)> = HashMap::new();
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
                let log_t = hex(f[2]);
                let log_rho = hex(f[3]);
                let (zbar, xa) = &mixes[&f[4].parse::<usize>().unwrap()];
                let mut factors = [1.0; 10];
                factors[8] = hex(f[5]);

                // get_op_mono_args.
                let args = get_op_mono_args(xa, 1e-10, &Z, &A, &factors)
                    .expect("get_op_mono_args");
                let nel: usize = r[3].parse().unwrap();
                let izzp: Vec<i32> =
                    r[4].split(',').map(|s| s.parse().unwrap()).collect();
                let same_args = args.nel == nel
                    && args.izzp[..nel] == izzp[..]
                    && args.fap[..nel]
                        .iter()
                        .map(|x| x.to_bits())
                        .collect::<Vec<_>>()
                        == hex_list(&r[5])
                    && args.fac[..nel]
                        .iter()
                        .map(|x| x.to_bits())
                        .collect::<Vec<_>>()
                        == hex_list(&r[6]);
                if same_args {
                    args_same += 1;
                } else if mismatches.len() < 20 {
                    mismatches.push(format!(
                        "call {n_call}: get_op_mono_args differs"
                    ));
                }

                // op_mono_get_kap.
                let ierr_op: i32 = r[7].parse().unwrap();
                let want_op =
                    [hex(&r[8]), hex(&r[9]), hex(&r[10])].map(f64::to_bits);
                let got = op_mono_get_kap(&data, &args, log_t, log_rho, true);
                let (ok, c) = match &got {
                    Ok(g) => (
                        ierr_op == 0
                            && [g.g1, g.gx1, g.gy1].map(f64::to_bits)
                                == want_op,
                        0,
                    ),
                    Err(e) => (code(e) == ierr_op, code(e)),
                };
                let e = op_codes.entry(ierr_op).or_default();
                e.0 += 1;
                if ok {
                    e.1 += 1;
                    op_same += 1;
                } else if mismatches.len() < 20 {
                    mismatches.push(format!(
                        "call {n_call} logT {log_t} logRho {log_rho}: op_mono_get_kap \
                         SPYRES ierr {c} {got:?}, MESA ierr {ierr_op} {want_op:016X?}"
                    ));
                }

                // kap_get_op_mono.
                let ierr_kgo: i32 = r[11].parse().unwrap();
                let want = [hex(&r[12]), hex(&r[13]), hex(&r[14])];
                let got = kap_get_op_mono(
                    &data, &cfg, *zbar, log_rho, log_t, &args, true,
                );
                let ok = match &got {
                    Ok(k) if k.ierr == 0 => {
                        ierr_kgo == 0
                            && [k.kap, k.dlnkap_dlnrho, k.dlnkap_dlnt]
                                .map(f64::to_bits)
                                == want.map(f64::to_bits)
                    }
                    // `combine_rad_with_conduction` returned -1 at a bad
                    // value: compare what it had set.
                    Ok(k) => {
                        ierr_kgo == k.ierr
                            && k.kap.to_bits() == want[0].to_bits()
                    }
                    Err(e) => code(e) == ierr_kgo,
                };
                let e = kgo_codes.entry(ierr_kgo).or_default();
                e.0 += 1;
                if ok {
                    e.1 += 1;
                    kgo_same += 1;
                } else if mismatches.len() < 20 {
                    mismatches.push(format!(
                        "call {n_call} logT {log_t} logRho {log_rho}: kap_get_op_mono \
                         SPYRES {got:?}, MESA ierr {ierr_kgo} {want:?}"
                    ));
                }
            }
            other => panic!("unknown calls.tsv row {other}"),
        }
    }
    assert_eq!(n_call, refs.len());
    eprintln!("get_op_mono_args (nel, izzp, fap, fac): {args_same}/{n_call} bit-identical");
    eprintln!("op_mono_get_kap: {op_same}/{n_call} identical (ierr, and g1/gx1/gy1 where ierr = 0)");
    let mut codes: Vec<_> = op_codes.keys().copied().collect();
    codes.sort_unstable();
    for c in codes {
        let (t, s) = op_codes[&c];
        eprintln!("  ierr {c}: {s}/{t}");
    }
    eprintln!("kap_get_op_mono: {kgo_same}/{n_call} identical (ierr, and kap with its partials where ierr = 0)");
    let mut codes: Vec<_> = kgo_codes.keys().copied().collect();
    codes.sort_unstable();
    for c in codes {
        let (t, s) = kgo_codes[&c];
        eprintln!("  ierr {c}: {s}/{t}");
    }
    for m in &mismatches {
        eprintln!("MISMATCH {m}");
    }
    assert!(mismatches.is_empty(), "{} mismatches", mismatches.len());
}
