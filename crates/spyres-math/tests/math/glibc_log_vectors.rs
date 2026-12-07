// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit checks of `spyres_math::glibc::{log, log10}` against host
//! glibc 2.39 values recorded on `x86_64` Linux with FMA and AVX2 (`#198`,
//! `#198`).
//!
//! The expected values are in `tests/data/glibc_2_39/glibc_log_vectors.txt`,
//! written by `tests/data/glibc_2_39/gen_glibc_log_vectors.c`, so these tests
//! do not call the platform libm and run unchanged on `aarch64`. The file
//! holds explicit input/output pairs (edge cases and the first 8,192 inputs of
//! the seeded stream) and FNV-1a digests of the outputs over 10,000,000
//! stream inputs, which the tests regenerate from the recorded seed.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use spyres_math::{glibc, intrinsic_log, libm_log, libm_log10};

const LO: u64 = 0x3fee_0000_0000_0000;
const HI: u64 = 0x3ff1_0900_0000_0000;

/// `SplitMix64`, as `splitmix64()` in `gen_glibc_log_vectors.c`.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// Input class by stream index, as `input()` in `gen_glibc_log_vectors.c`.
fn input(i: u64, u: u64) -> u64 {
    const EDGES: [u64; 4] =
        [LO, HI, 0x3fe6_0000_0000_0000, 0x0010_0000_0000_0000];
    match i % 8 {
        0 => u,
        1 => {
            0x0010_0000_0000_0000
                + u % (0x7ff0_0000_0000_0000 - 0x0010_0000_0000_0000)
        }
        2 => u % 0x7ff0_0000_0000_0000,
        3 => LO + u % (HI - LO),
        4 => 0x3ff0_0000_0000_0000 - (1 << 24) + u % (1 << 25),
        5 => u & 0x000f_ffff_ffff_ffff,
        6 => 0x3fe0_0000_0000_0000 + u % 0x0020_0000_0000_0000,
        _ => {
            let edge = usize::try_from(u >> 62).expect("two bits");
            EDGES[edge] - (1 << 16) + u % (1 << 17)
        }
    }
}

struct Vectors {
    header: BTreeMap<String, String>,
    explicit: BTreeMap<String, Vec<(u64, u64)>>,
    digests: BTreeMap<String, Vec<(u64, u64, u64)>>,
}

fn load() -> Vectors {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/glibc_2_39/glibc_log_vectors.txt");
    let raw = fs::read_to_string(&path).expect("read glibc_log_vectors.txt");
    let mut v = Vectors {
        header: BTreeMap::new(),
        explicit: BTreeMap::new(),
        digests: BTreeMap::new(),
    };
    let mut section = (String::new(), String::new());
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("# ") {
            if let Some((k, val)) = rest.split_once(": ") {
                v.header.insert(k.to_string(), val.to_string());
            }
            continue;
        }
        if let Some(inner) =
            line.strip_prefix('[').and_then(|s| s.strip_suffix(']'))
        {
            let (name, kind) = inner.split_once(':').expect("[fn:kind]");
            section = (name.to_string(), kind.to_string());
            continue;
        }
        let f: Vec<&str> = line.split_whitespace().collect();
        let hex = |s: &str| u64::from_str_radix(s, 16).expect("hex");
        match section.1.as_str() {
            "explicit" => v
                .explicit
                .entry(section.0.clone())
                .or_default()
                .push((hex(f[0]), hex(f[1]))),
            "digest" => v.digests.entry(section.0.clone()).or_default().push((
                f[0].parse().expect("chunk"),
                f[1].parse().expect("count"),
                hex(f[2]),
            )),
            other => panic!("line outside a section ({other:?}): {line}"),
        }
    }
    v
}

fn eval(name: &str, x: f64) -> f64 {
    match name {
        "log" => glibc::log(x),
        "log10" => glibc::log10(x),
        other => panic!("unknown function {other}"),
    }
}

fn header_u64(v: &Vectors, key: &str) -> u64 {
    let s = &v.header[key];
    s.strip_prefix("0x").map_or_else(
        || s.parse().expect("decimal"),
        |h| u64::from_str_radix(h, 16).expect("hex"),
    )
}

#[test]
fn test_vector_file_records_glibc_2_39_fma_host_provenance() {
    let v = load();
    assert_eq!(v.header["glibc_version"], "2.39 (stable)");
    assert!(v.header["host"].starts_with("x86_64 Linux"));
    assert!(v.header["host"].contains("GLIBC 2.39"));
    assert_eq!(v.header["cpu_path"], "FMA+AVX2 (ifunc selects __log_fma)");
    assert_eq!(header_u64(&v, "seed"), 0x2604_0100_0000_0198);
    assert_eq!(header_u64(&v, "count"), 10_000_000);
}

#[test]
fn test_glibc_log_and_log10_match_host_explicit_vectors_bit_for_bit() {
    let v = load();
    for name in ["log", "log10"] {
        let rows = &v.explicit[name];
        assert_eq!(rows.len(), 33 + 8_192, "{name} explicit rows");
        let mut mismatches = Vec::new();
        for &(x, want) in rows {
            let got = eval(name, f64::from_bits(x)).to_bits();
            if got != want {
                mismatches
                    .push(format!("{x:016X}: want {want:016X} got {got:016X}"));
            }
        }
        assert!(mismatches.is_empty(), "{name}: {mismatches:?}");
    }
}

#[test]
fn test_glibc_log_and_log10_match_host_digests_over_ten_million_seeded_inputs()
{
    let v = load();
    let seed = header_u64(&v, "seed");
    let count = header_u64(&v, "count");
    let chunk = header_u64(&v, "chunk");
    for name in ["log", "log10"] {
        let want = &v.digests[name];
        assert_eq!(want.len() as u64, count / chunk, "{name} digest chunks");
        let mut rng = SplitMix64(seed);
        let mut h = 0_u64;
        let mut got = Vec::new();
        for i in 0..count {
            if i % chunk == 0 {
                h = 0xcbf2_9ce4_8422_2325;
            }
            let y = eval(name, f64::from_bits(input(i, rng.next()))).to_bits();
            for byte in y.to_le_bytes() {
                h ^= u64::from(byte);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            if i % chunk == chunk - 1 {
                got.push((i / chunk, chunk, h));
            }
        }
        assert_eq!(&got, want, "{name}: chunk digests differ from host glibc");
    }
}

#[test]
fn test_glibc_log_returns_reference_build_value_at_198_first_divergence() {
    // `star/private/rsp_relax_env.f90:1020`, zone 197 of
    // star/rsp_Type_II_Cepheid: the reference build's glibc gives ...D8, the
    // correctly rounded value is ...D9.
    let q = f64::from_bits(0x3fec_87b2_e8d2_1e1b);
    assert_eq!(glibc::log(q).to_bits(), 0xbfbd_6209_1d70_b7d8);
    assert_eq!(libm_log(q).to_bits(), 0xbfbd_6209_1d70_b7d8);
    assert_eq!(intrinsic_log(q).to_bits(), 0xbfbd_6209_1d70_b7d9);
}

#[test]
fn test_libm_log_and_log10_route_to_glibc_transcription_in_default_strict_mode()
{
    let mut rng = SplitMix64(0x0198);
    for i in 0..100_000 {
        let x = f64::from_bits(input(i, rng.next()));
        assert_eq!(libm_log(x).to_bits(), glibc::log(x).to_bits());
        assert_eq!(libm_log10(x).to_bits(), glibc::log10(x).to_bits());
    }
}
