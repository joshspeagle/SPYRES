// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit checks of `spyres_math::glibc::{exp, pow}` against host
//! glibc 2.39 values recorded on `x86_64` Linux with FMA and AVX2 (`#198`,
//! `#198`).
//!
//! The expected values are in
//! `tests/data/glibc_2_39/glibc_exp_pow_vectors.txt`, written by `tests/data/glibc_2_39/gen_glibc_exp_pow_vectors.c`, so these
//! tests do not call the platform libm and run unchanged on `aarch64`. The
//! file holds explicit input/output rows (edge cases, every pair of `pow` edge
//! values, and the first 8,192 inputs of each seeded stream) and FNV-1a
//! digests of the outputs over 10,000,000 stream inputs per function, which
//! the tests regenerate from the recorded seed.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use spyres_math::{glibc, intrinsic_pow, libm_exp, libm_pow};

const SIGN: u64 = 0x8000_0000_0000_0000;

/// `SplitMix64`, as `splitmix64()` in `gen_glibc_exp_pow_vectors.c`.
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

/// `span()` in the generator: a pattern in `[lo, hi)` with `s`'s sign bit.
fn span(u: u64, lo: u64, hi: u64, s: u64) -> u64 {
    (lo + u % (hi - lo)) | (s & SIGN)
}

/// `exp_input()` in the generator.
fn exp_input(i: u64, u: u64) -> u64 {
    match i % 8 {
        0 => u,
        1 => span(u, 0x3c90_0000_0000_0000, 0x4080_0000_0000_0000, u << 63),
        2 => span(u, 0x4080_0000_0000_0000, 0x4090_0000_0000_0000, u << 63),
        3 => span(u, 0x4086_20a2_d000_0000, 0x4087_4999_9999_9999, !0),
        4 => span(u, 0, 0x3c90_0000_0000_0000, u << 63),
        5 => span(u, 0x3e10_0000_0000_0000, 0x3ff0_0000_0000_0000, u << 63),
        6 => span(u, 0x3ff0_0000_0000_0000, 0x4050_0000_0000_0000, u << 63),
        _ => span(u, 0x4085_e000_0000_0000, 0x4086_30a3_d70a_3d71, 0),
    }
}

/// `POW_EDGE` in the generator.
const POW_EDGE: [u64; 39] = [
    0x0000_0000_0000_0000,
    0x8000_0000_0000_0000,
    0x0000_0000_0000_0001,
    0x8000_0000_0000_0001,
    0x000f_ffff_ffff_ffff,
    0x0010_0000_0000_0000,
    0x7fef_ffff_ffff_ffff,
    0xffef_ffff_ffff_ffff,
    0x7ff0_0000_0000_0000,
    0xfff0_0000_0000_0000,
    0x7ff8_0000_0000_0000,
    0xfff8_0000_0000_0013,
    0x7ff0_0000_0000_0001,
    0x3ff0_0000_0000_0000,
    0xbff0_0000_0000_0000,
    0x3fef_ffff_ffff_ffff,
    0x3ff0_0000_0000_0001,
    0x4000_0000_0000_0000,
    0xc000_0000_0000_0000,
    0x4008_0000_0000_0000,
    0xc008_0000_0000_0000,
    0x3fe0_0000_0000_0000,
    0x3fd0_0000_0000_0000,
    0x3ff8_0000_0000_0000,
    0x4024_0000_0000_0000,
    0x3bd0_0000_0000_0000,
    0xbbd0_0000_0000_0000,
    0x43e0_0000_0000_0000,
    0xc3e0_0000_0000_0000,
    0x4340_0000_0000_0000,
    0x4330_0000_0000_0001,
    0x408f_4000_0000_0000,
    0xc08f_4000_0000_0000,
    0x4122_7f42_fb00_3ed7,
    0x403f_0000_0000_0000,
    0x4322_0a0c_843a_23d7,
    0x4025_5761_3734_b79c,
    0x3f65_119f_9a5f_94e1,
    0xc000_acec_b305_b6c8,
];

fn edge(u: u64) -> u64 {
    POW_EDGE[usize::try_from((u >> 1) % POW_EDGE.len() as u64).expect("idx")]
}

/// `pow_input()` in the generator.
fn pow_input(i: u64, u1: u64, u2: u64) -> (u64, u64) {
    const X_1E_M10: u64 = 0x3ddb_7cdf_d9d7_bdbb;
    const X_1E_10: u64 = 0x4202_a05f_2000_0000;
    match i % 8 {
        0 => (u1, u2),
        1 => (
            span(u1, 0x0010_0000_0000_0000, 0x7ff0_0000_0000_0000, 0),
            span(u2, 0x3f50_0000_0000_0000, 0x4020_0000_0000_0001, u2 << 63),
        ),
        2 => (span(u1, X_1E_M10, X_1E_10, 0), 0x3fd0_0000_0000_0000),
        3 => (span(u1, X_1E_M10, X_1E_10, 0), 0x3ff8_0000_0000_0000),
        4 => (
            0x4024_0000_0000_0000,
            span(u2, 0x3eb0_0000_0000_0000, 0x4040_0000_0000_0000, u2 << 63),
        ),
        5 => (
            span(u1, 0x3fe0_0000_0000_0000, 0x4000_0000_0000_0000, 0),
            span(u2, 0x3f50_0000_0000_0000, 0x4090_0000_0000_0000, u2 << 63),
        ),
        6 => {
            let x = span(u1, 0x0010_0000_0000_0000, 0x7ff0_0000_0000_0000, !0);
            let y = if u2 & 1 != 0 {
                let n = i64::try_from((u2 >> 1) % 201).expect("small") - 100;
                #[allow(clippy::cast_precision_loss)]
                let d = n as f64;
                d.to_bits()
            } else {
                span(
                    u2 >> 1,
                    0x3f50_0000_0000_0000,
                    0x4020_0000_0000_0000,
                    u2 << 62,
                )
            };
            (x, y)
        }
        _ => {
            let x = if u1 & 1 != 0 { edge(u1) } else { u1 };
            let y = if u2 & 1 != 0 { edge(u2) } else { u2 };
            if u1 & 1 == 0 && u2 & 1 == 0 {
                (edge(u1), y)
            } else {
                (x, y)
            }
        }
    }
}

struct Vectors {
    header: BTreeMap<String, String>,
    explicit: BTreeMap<String, Vec<Vec<u64>>>,
    digests: BTreeMap<String, Vec<(u64, u64, u64)>>,
}

fn load() -> Vectors {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/glibc_2_39/glibc_exp_pow_vectors.txt");
    let raw =
        fs::read_to_string(&path).expect("read glibc_exp_pow_vectors.txt");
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
                .push(f.iter().map(|s| hex(s)).collect()),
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

fn header_u64(v: &Vectors, key: &str) -> u64 {
    let s = &v.header[key];
    s.strip_prefix("0x").map_or_else(
        || s.parse().expect("decimal"),
        |h| u64::from_str_radix(h, 16).expect("hex"),
    )
}

fn fnv(mut h: u64, y: u64) -> u64 {
    for byte in y.to_le_bytes() {
        h ^= u64::from(byte);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[test]
fn test_exp_pow_vector_file_records_glibc_2_39_fma_host_provenance() {
    let v = load();
    assert_eq!(v.header["glibc_version"], "2.39 (stable)");
    assert!(v.header["host"].starts_with("x86_64 Linux"));
    assert!(v.header["host"].contains("GLIBC 2.39"));
    assert_eq!(
        v.header["cpu_path"],
        "FMA+AVX2 (ifunc selects __exp_fma and __pow_fma)"
    );
    assert_eq!(header_u64(&v, "seed"), 0x2604_0100_0000_0199);
    assert_eq!(header_u64(&v, "count"), 10_000_000);
}

#[test]
fn test_glibc_exp_and_pow_match_host_explicit_vectors_bit_for_bit() {
    let v = load();
    let exp_rows = &v.explicit["exp"];
    assert_eq!(exp_rows.len(), 30 + 8_192, "exp explicit rows");
    let pow_rows = &v.explicit["pow"];
    assert_eq!(pow_rows.len(), 39 * 39 + 8_192, "pow explicit rows");
    let mut mismatches = Vec::new();
    for r in exp_rows {
        let got = glibc::exp(f64::from_bits(r[0])).to_bits();
        if got != r[1] {
            mismatches.push(format!(
                "exp {:016X}: want {:016X} got {got:016X}",
                r[0], r[1]
            ));
        }
    }
    for r in pow_rows {
        let got =
            glibc::pow(f64::from_bits(r[0]), f64::from_bits(r[1])).to_bits();
        if got != r[2] {
            mismatches.push(format!(
                "pow {:016X} {:016X}: want {:016X} got {got:016X}",
                r[0], r[1], r[2]
            ));
        }
    }
    assert!(
        mismatches.is_empty(),
        "{} mismatches: {mismatches:?}",
        mismatches.len()
    );
}

#[test]
fn test_glibc_exp_and_pow_match_host_digests_over_ten_million_seeded_inputs() {
    let v = load();
    let seed = header_u64(&v, "seed");
    let count = header_u64(&v, "count");
    let chunk = header_u64(&v, "chunk");
    for name in ["exp", "pow"] {
        let mut rng = SplitMix64(seed);
        let mut h = 0_u64;
        let mut got = Vec::new();
        for i in 0..count {
            if i % chunk == 0 {
                h = 0xcbf2_9ce4_8422_2325;
            }
            let y = if name == "exp" {
                glibc::exp(f64::from_bits(exp_input(i, rng.next())))
            } else {
                let (u1, u2) = (rng.next(), rng.next());
                let (x, y) = pow_input(i, u1, u2);
                glibc::pow(f64::from_bits(x), f64::from_bits(y))
            };
            h = fnv(h, y.to_bits());
            if i % chunk == chunk - 1 {
                got.push((i / chunk, chunk, h));
            }
        }
        assert_eq!(got.len() as u64, count / chunk);
        assert_eq!(
            &got, &v.digests[name],
            "{name}: chunk digests differ from host glibc"
        );
    }
}

#[test]
fn test_glibc_pow_returns_reference_build_values_where_crlibm_rn_differs() {
    // The 3 `intrinsic_pow` rows of the MESA 26.4.1 reference vectors
    // (`benchmarks/fortran_mesa/math_hex_vectors/mesa_26_4_1_math_vectors.txt`)
    // on which `crlibm` RN is 1 ULP away.
    for (x, y, want) in [
        (
            0x4122_7f42_fb00_3ed7_u64,
            0x403f_0000_0000_0000_u64,
            0x6526_6900_73d9_8d48_u64,
        ),
        (
            0x4322_0a0c_843a_23d7,
            0x4025_5761_3734_b79c,
            0x6210_922d_c1bb_1f8f,
        ),
        (
            0x3f65_119f_9a5f_94e1,
            0xc000_acec_b305_b6c8,
            0x410e_8892_15b9_be22,
        ),
    ] {
        let (x, y) = (f64::from_bits(x), f64::from_bits(y));
        assert_eq!(glibc::pow(x, y).to_bits(), want);
        assert_eq!(libm_pow(x, y).to_bits(), want);
        assert_ne!(intrinsic_pow(x, y).to_bits(), want);
    }
}

#[test]
fn test_libm_exp_and_pow_route_to_glibc_transcription_in_default_strict_mode() {
    let mut rng = SplitMix64(0x0199);
    for i in 0..100_000 {
        let x = f64::from_bits(exp_input(i, rng.next()));
        assert_eq!(libm_exp(x).to_bits(), glibc::exp(x).to_bits());
        let (a, b) = pow_input(i, rng.next(), rng.next());
        let (a, b) = (f64::from_bits(a), f64::from_bits(b));
        assert_eq!(libm_pow(a, b).to_bits(), glibc::pow(a, b).to_bits());
    }
}
