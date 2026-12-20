// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit check of the OP4STARS loader against MESA 26.4.1's own
//! `op_dload` (`kap/private/op_load.f:33-394`, `#286`).
//!
//! The reference `benchmarks/fortran_mesa/op_mono_op4stars/
//! mesa_26_4_1_op4stars_reference.tsv` was written by
//! `gen_op4stars_oracle.f90`, which calls MESA's compiled loader on the text
//! data. It holds every scalar, `jn1`, `jn2`, `int`, `U` and `msh`'s `uf` in
//! full, the other arrays at fixed points, and digests of every array in
//! Fortran memory order.
//!
//! The data are the on-demand `op_mono_op4stars` bundle, so the test is
//! `#[ignore]` and declared in `benchmarks/history_harness/known_gaps.toml`.
//! Run it with `cargo test --release -p spyres-kap --test
//! op_mono_op4stars_286_test -- --ignored` and `MESA_OP_MONO_DATA_PATH`
//! naming the `OP4STARS_1.3/mono` directory (the variable upstream reads). Run
//! that way, an unset variable, a missing file or any mismatch fails. It holds
//! about 1.3 GB while it runs.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use spyres_kap::op_mono::op4stars::{idx3, idx4};
use spyres_kap::op_mono::{load_op_mono_data, Op4Stars};

const POLY_BASE: u64 = 65_599;
const POLY_MOD: u64 = 2_147_483_647;
const YY2_BLOCK: usize = 10_000_000;

/// `(sum_lo, sum_hi, poly)` over 32-bit patterns, as `upd` in the driver.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Digest {
    sum_lo: u64,
    sum_hi: u64,
    poly: u64,
}

impl Digest {
    fn update(&mut self, bits: u32) {
        let lo = u64::from(bits & 0xFFFF);
        let hi = u64::from(bits >> 16);
        self.poly = (self.poly * POLY_BASE + lo) % POLY_MOD;
        self.poly = (self.poly * POLY_BASE + hi) % POLY_MOD;
        self.sum_lo += lo;
        self.sum_hi += hi;
    }

    fn of(bits: impl Iterator<Item = u32>) -> Self {
        let mut d = Self::default();
        for b in bits {
            d.update(b);
        }
        d
    }
}

fn rb(v: &[f32]) -> impl Iterator<Item = u32> + '_ {
    v.iter().map(|x| x.to_bits())
}

fn ib(v: &[i32]) -> impl Iterator<Item = u32> + '_ {
    v.iter().map(|&x| x.cast_unsigned())
}

fn env_path(var: &str) -> PathBuf {
    let raw = std::env::var_os(var).unwrap_or_else(|| {
        panic!("{var} is not set: this test needs the op_mono_op4stars data (#286)")
    });
    let path = PathBuf::from(raw);
    assert!(path.exists(), "{var}={}: not found", path.display());
    path
}

/// The process-global load, timed on first use.
fn data() -> Arc<Op4Stars> {
    let dir = env_path("MESA_OP_MONO_DATA_PATH");
    let t0 = Instant::now();
    let d = load_op_mono_data(&dir).unwrap_or_else(|e| panic!("op_dload: {e}"));
    eprintln!("load_op_mono_data: {:.3} s", t0.elapsed().as_secs_f64());
    d
}

fn reference_rows() -> Vec<Vec<String>> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "../../benchmarks/fortran_mesa/op_mono_op4stars/\
         mesa_26_4_1_op4stars_reference.tsv",
    );
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
        .lines()
        .filter(|l| !l.starts_with('#') && !l.starts_with("kind\t"))
        .map(|l| l.split('\t').map(str::to_string).collect())
        .collect()
}

fn hex32(s: &str) -> u32 {
    u32::from_str_radix(s, 16).unwrap_or_else(|_| panic!("bad hex {s}"))
}

/// A decimal `INTEGER` value as its 32-bit pattern.
fn int32(s: &str) -> u32 {
    s.parse::<i32>()
        .unwrap_or_else(|_| panic!("bad integer {s}"))
        .cast_unsigned()
}

fn n(s: &str) -> i64 {
    s.parse().unwrap_or_else(|_| panic!("bad integer {s}"))
}

fn u(s: &str) -> usize {
    usize::try_from(n(s)).unwrap()
}

#[test]
#[ignore = "#1999: needs the on-demand op_mono_op4stars bundle (set MESA_OP_MONO_DATA_PATH)"]
#[allow(clippy::too_many_lines)] // one table of reference kinds
fn op4stars_load_matches_mesa_op_dload_bit_for_bit() {
    let d = data();
    let m = d.msh().unwrap();
    let real_scalar = |name: &str| -> Option<f32> {
        Some(match name {
            "dv" => d.dv,
            "dv1" => d.dv1,
            "umin" => d.umin,
            "umax" => d.umax,
            "msh_dv" => m.dv,
            "msh_dscat" => m.dscat,
            _ => return None,
        })
    };
    let int_scalar = |name: &str| -> Option<i32> {
        Some(match name {
            "ntotv" => d.ntotv,
            "itot" => d.itot,
            "cimesh_nn" => d.cnn,
            "ite1" => d.ite1,
            "ite2" => d.ite2,
            "ite3" => d.ite3,
            "jne3" => d.jne3,
            "ntotp" => d.ntotp,
            "nc" => d.nc,
            "nf" => d.nf,
            "msh_ntot" => m.ntot,
            _ => return None,
        })
    };
    let real_arrays: [(&str, &[f32]); 13] = [
        ("umesh", &d.umesh),
        ("semesh", &d.semesh),
        ("cimesh_u", &d.cu),
        ("cimesh_aa", &d.aa),
        ("cimesh_bb", &d.bb),
        ("epatom", &d.epatom),
        ("oplnck", &d.oplnck),
        ("fionp", &d.fionp),
        ("yy2", &d.yy2),
        ("yx", &d.yx),
        ("msh_uf", &m.uf),
        ("msh_umesh", &m.umesh),
        ("msh_semesh", &m.semesh),
    ];
    let int_arrays: [(&str, &[i32]); 12] = [
        ("cimesh_in", &d.cin),
        ("jn1", &d.jn1),
        ("jn2", &d.jn2),
        ("int", &d.int),
        ("ne1p", &d.ne1p),
        ("ne2p", &d.ne2p),
        ("np", &d.np),
        ("kp1", &d.kp1),
        ("kp2", &d.kp2),
        ("kp3", &d.kp3),
        ("npp", &d.npp),
        ("nx", &d.nx),
    ];
    let real_of =
        |k: &str| real_arrays.iter().find(|(n, _)| *n == k).map(|(_, a)| *a);
    let int_of =
        |k: &str| int_arrays.iter().find(|(n, _)| *n == k).map(|(_, a)| *a);
    // Flat index of a value row: e3 arrays by (n, itt, jnn), fionp by
    // (ne, n, itt, jnn), uf from 0, everything else 1-based.
    let flat = |kind: &str, r: &[String]| -> usize {
        match kind {
            "epatom" | "oplnck" | "ne1p" | "ne2p" | "np" | "kp1" | "kp2"
            | "kp3" | "npp" => idx3(u(&r[1]), u(&r[2]), u(&r[3])),
            "fionp" => idx4(
                i32::try_from(n(&r[1])).unwrap(),
                u(&r[2]),
                u(&r[3]),
                u(&r[4]),
            ),
            "msh_uf" => u(&r[1]),
            _ => u(&r[1]) - 1,
        }
    };

    let (mut values, mut digests, mut synth) = (0_usize, 0_usize, 0_usize);
    let mut bad: Vec<String> = Vec::new();
    for r in reference_rows() {
        let kind = r[0].as_str();
        if let Some(name) = kind.strip_prefix("digest_") {
            let want = Digest {
                sum_lo: r[2].parse().unwrap(),
                sum_hi: r[3].parse().unwrap(),
                poly: r[4].parse().unwrap(),
            };
            let got = if name == "yy2_block" {
                let k = u(&r[1]);
                Digest::of(rb(&d.yy2[(k - 1) * YY2_BLOCK..k * YY2_BLOCK]))
            } else if let Some(a) = real_of(name) {
                Digest::of(rb(a))
            } else if let Some(a) = int_of(name) {
                Digest::of(ib(a))
            } else {
                panic!("unknown digest {name}");
            };
            if got != want {
                bad.push(format!(
                    "digest {name} {}: {got:?} != {want:?}",
                    r[1]
                ));
            }
            digests += 1;
            continue;
        }
        if kind.starts_with("synth_") {
            // Checked without data by the fortran_read unit tests.
            synth += 1;
            continue;
        }
        let (got, want) = if let Some(x) = real_scalar(kind) {
            (x.to_bits(), hex32(&r[5]))
        } else if let Some(x) = int_scalar(kind) {
            (x.cast_unsigned(), int32(&r[5]))
        } else if let Some(a) = real_of(kind) {
            (a[flat(kind, &r)].to_bits(), hex32(&r[5]))
        } else if let Some(a) = int_of(kind) {
            (a[flat(kind, &r)].cast_unsigned(), int32(&r[5]))
        } else {
            panic!("unknown kind {kind}");
        };
        if got != want {
            bad.push(format!("{}: {got:08X} != {want:08X}", r[..5].join(" ")));
        }
        values += 1;
    }
    eprintln!(
        "op_dload reference: {values} values and {digests} digests compared \
         ({synth} synthetic rows checked by the unit tests)"
    );
    assert!(
        bad.is_empty(),
        "{} mismatches, first: {:?}",
        bad.len(),
        &bad[..bad.len().min(20)]
    );
    assert!(values > 2000 && digests > 50, "reference too small");
}
