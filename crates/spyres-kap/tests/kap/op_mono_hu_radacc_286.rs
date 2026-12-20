// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit check of the `'hu'` OP monochromatic radiative accelerations
//! against MESA `26.4.1`'s own compiled `op_mono_get_radacc` (`#286`,
//! package P4).
//!
//! The reference `benchmarks/fortran_mesa/op_mono_hu_radacc/
//! mesa_26_4_1_hu_radacc_reference.tsv` was written by
//! `gen_hu_radacc_oracle.f90`, which runs the `rcall` rows of `calls.tsv`
//! through `kap_lib::op_mono_get_radacc` (`kap/public/kap_lib.f90:482-514`,
//! `kap/private/op_eval.f90:67-242`, `kap/private/op_radacc.f90`) for the
//! nine diffusion classes of `star/radiative_levitation` with Fe and Ni
//! selected. This test runs the same calls through [`op_mono_get_radacc`] and
//! compares every `ierr`, and `g1` and `grl1` where `ierr = 0`.
//!
//! The data are the on-demand `op_mono_op4stars` bundle, so the test is
//! `#[ignore]` and declared in `benchmarks/history_harness/known_gaps.toml`.
//! Run it with `MESA_OP_MONO_DATA_PATH=<OP4STARS_1.3/mono> cargo test
//! --release -p spyres-kap --test op_mono_hu_radacc_286_test -- --ignored
//! --nocapture`; it fails when the variable is unset. It holds about 1.3 GB.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use spyres_kap::op_mono::{
    load_op_mono_data, op_mono_get_radacc, OpMonoArgs, OpMonoError,
};

/// Atomic numbers and masses of the nine classes (h1, he4, c12, n14, o16,
/// ne20, mg24, fe56, ni58).
const IZ: [i32; 9] = [1, 2, 6, 7, 8, 10, 12, 26, 28];
const A: [f64; 9] = [1.0, 4.0, 12.0, 14.0, 16.0, 20.0, 24.0, 56.0, 58.0];
const IZK: [i32; 2] = [26, 28];

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/fortran_mesa/op_mono_hu_radacc")
}

fn hex(s: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(s.trim(), 16).expect("hex field"))
}

#[test]
#[ignore = "#1999: needs the on-demand op_mono_op4stars bundle (MESA_OP_MONO_DATA_PATH) and about 1.3 GB"]
fn hu_radacc_matches_mesa_26_4_1_bit_for_bit() {
    let dir = std::env::var("MESA_OP_MONO_DATA_PATH").expect(
        "set MESA_OP_MONO_DATA_PATH to the OP4STARS_1.3/mono directory",
    );
    let data = load_op_mono_data(Path::new(&dir)).expect("op_dload");
    let calls = std::fs::read_to_string(data_dir().join("calls.tsv")).unwrap();
    let reference = std::fs::read_to_string(
        data_dir().join("mesa_26_4_1_hu_radacc_reference.tsv"),
    )
    .unwrap();
    let refs: Vec<Vec<&str>> = reference
        .lines()
        .filter(|l| l.starts_with("rc\t"))
        .map(|l| l.split('\t').collect())
        .collect();

    let mut n = 0;
    let mut by_ierr: HashMap<i32, (usize, usize)> = HashMap::new();
    let mut mismatches: Vec<String> = Vec::new();
    for line in calls.lines().filter(|l| l.starts_with("rcall\t")) {
        let f: Vec<&str> = line.split('\t').collect();
        let rf = &refs[n];
        n += 1;
        let (log_t, log_rho, flux, fe) =
            (hex(f[1]), hex(f[2]), hex(f[3]), hex(f[4]));
        let x: Vec<f64> = (0..9).map(|i| hex(f[5 + i])).collect();
        // `set1_g_rad_hu`'s number fractions (`diffusion_procs.f90:1627-1643`).
        let mut tot = 0.0_f64;
        let mut fa = vec![0.0_f64; 9];
        for i in 0..9 {
            fa[i] = x[i] / A[i];
            tot += fa[i];
        }
        for v in &mut fa {
            *v /= tot;
        }
        let mut fac = vec![1.0_f64; 9];
        fac[7] = fe;
        let args = OpMonoArgs {
            nel: 9,
            izzp: IZ.to_vec(),
            fap: fa,
            fac,
        };
        let want_ierr: i32 = rf[2].parse().unwrap();
        let want = [hex(rf[3]), hex(rf[4]), hex(rf[5])].map(f64::to_bits);
        let got =
            op_mono_get_radacc(&data, &IZK, &args, flux, log_t, log_rho, true);
        let ok = match &got {
            Ok(r) => {
                want_ierr == 0
                    && [r.g1, r.grl1[0], r.grl1[1]].map(f64::to_bits) == want
            }
            Err(OpMonoError::Ierr(c, _)) => *c == want_ierr,
            Err(e) => panic!("rcall {n}: unexpected error {e}"),
        };
        let e = by_ierr.entry(want_ierr).or_default();
        e.0 += 1;
        if ok {
            e.1 += 1;
        } else if mismatches.len() < 20 {
            mismatches.push(format!(
                "rcall {n} logT {log_t} logRho {log_rho}: SPYRES {got:?}, \
                 MESA ierr {want_ierr} {want:016X?}"
            ));
        }
    }
    assert_eq!(n, refs.len());
    let mut codes: Vec<_> = by_ierr.keys().copied().collect();
    codes.sort_unstable();
    for c in codes {
        let (t, s) = by_ierr[&c];
        eprintln!(
            "op_mono_get_radacc ierr {c}: {s}/{t} identical (g1 and grl1 \
             bit-identical where ierr = 0)"
        );
    }
    for m in &mismatches {
        eprintln!("MISMATCH {m}");
    }
    assert!(mismatches.is_empty(), "{} mismatches", mismatches.len());
}
