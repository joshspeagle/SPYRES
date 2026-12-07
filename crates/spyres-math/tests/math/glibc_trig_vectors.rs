// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit checks of `spyres_math::glibc::{sin, cos, tan, atan, atan2}`
//! against host glibc 2.39 values recorded on `x86_64` Linux with FMA and AVX2
//! (`#1301`).
//!
//! The expected values are in `tests/data/glibc_2_39/glibc_trig_vectors.txt`,
//! written by `tests/data/glibc_2_39/gen_glibc_trig_vectors.c`, so these tests
//! do not call the platform libm and run unchanged on `aarch64`. The file
//! holds explicit input/output pairs (edge cases, every edge pair for `atan2`,
//! and the first 4,096 inputs of the seeded stream) and FNV-1a digests of the
//! outputs over 10,000,000 stream inputs per function, which the tests
//! regenerate from the recorded seed.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use spyres_math::{glibc, libm_atan, libm_atan2, libm_cos, libm_sin, libm_tan};

const SIGN: u64 = 0x8000_0000_0000_0000;
const MANT: u64 = 0x000f_ffff_ffff_ffff;
const EXPM: u64 = 0x7ff0_0000_0000_0000;
const PIO2: u64 = 0x3ff9_21fb_5444_2d18;
const TWO52: u64 = 0x4330_0000_0000_0000;

/// Region boundaries of the glibc routines, as `TH[]` in
/// `gen_glibc_trig_vectors.c`.
const TH: [u64; 30] = [
    0x3fc0_20c4_9ba5_e354,
    0x3feb_6000_8637_bd06,
    0x4003_68fd_9fd3_6f7e,
    0x4199_21fb_3800_0000,
    0x4197_d784_0000_0000,
    0x4039_0000_0000_0000,
    0x3fe9_2f1a_9fbe_76c9,
    0x3faf_212d_7731_8fc5,
    0x3e4b_096c_fa78_006b,
    0x3fb0_0000_0000_0000,
    0x4030_0000_0000_0000,
    0x4334_9f9d_e2eb_d000,
    0x3e4b_b3d9_998b_6d36,
    0x3e50_0000_0000_0000,
    0x3e40_0000_0000_0000,
    0x5f30_0000_0000_0000,
    0x20b0_0000_0000_0000,
    0x0010_0000_0000_0000,
    0x3c90_0000_0000_0000,
    0x3ff0_0000_0000_0000,
    0x4008_0000_0000_0000,
    0x401c_0000_0000_0000,
    0x3feb_6000_0000_0000,
    0x4003_68fd_0000_0000,
    0x4199_21fb_0000_0000,
    0x3e4b_096c_0000_0000,
    0x3faf_212d_0000_0000,
    0x3fe9_2f1a_0000_0000,
    0x3e4b_b67a_0000_0000,
    0x4334_9ff2_0000_0000,
];

/// `SplitMix64`, as `splitmix64()` in `gen_glibc_trig_vectors.c`.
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

/// `rint52()` in `gen_glibc_trig_vectors.c`: ties-to-even integer via
/// `x + 2^52`.
fn rint52(x: f64) -> f64 {
    let t = f64::from_bits(TWO52 | (x.to_bits() & SIGN));
    if (x.to_bits() & !SIGN) >= TWO52 {
        return x;
    }
    (x + t) - t
}

/// Input class `c % 12`, as `in1()` in `gen_glibc_trig_vectors.c`.
#[allow(clippy::many_single_char_names)]
fn in1(c: u64, u: u64, e: u64) -> u64 {
    let sign = u & SIGN;
    let m = u & MANT;
    let pio2 = f64::from_bits(PIO2);
    match c % 12 {
        0 => u,
        1 => sign | m | ((0x3c0 + e % 0x80) << 52),
        2 => sign | m | ((0x3f0 + e % 0x20) << 52),
        3 => sign | m | ((0x3fe + e % 6) << 52),
        4 => sign | m | ((0x3fe + e % 0x1a) << 52),
        5 => sign | m | ((0x400 + e % 0x400) << 52),
        6 => sign | m,
        7 => {
            #[allow(clippy::cast_precision_loss, clippy::cast_possible_wrap)]
            let mut k = (e % 2_000_000) as i64 as f64 - 1_000_000.0;
            if c % 24 == 7 {
                k *= 1000.0;
            }
            (k * pio2).to_bits().wrapping_add(u % 9).wrapping_sub(4)
        }
        8 => {
            let x = f64::from_bits(sign | m | ((0x3ff + 27 + e % 0x3a0) << 52));
            let r = rint52(x / pio2) * pio2;
            r.to_bits().wrapping_add(u % 5).wrapping_sub(2)
        }
        9 => {
            #[allow(clippy::cast_possible_truncation)]
            let thr = TH[(e % TH.len() as u64) as usize];
            let off = (u % 65).wrapping_sub(32).wrapping_mul(1 + (u >> 16) % 3);
            let b = thr.wrapping_add(off);
            b | if (u >> 40) & 1 == 1 { 0 } else { sign }
        }
        10 => sign | m | ((0x3ff - e % 4) << 52),
        _ => sign | (e & EXPM) | m,
    }
}

/// `atan2` input pair `(y, x)` for stream index `i`, as `in2()`.
fn in2(i: u64, u: [u64; 4]) -> (u64, u64) {
    let x = in1(i, u[0], u[1]);
    let mut y = in1(i + 1 + u[3] % 11, u[2], u[3]);
    if i.is_multiple_of(3) {
        y = ((x & EXPM) | (y & (SIGN | MANT)))
            .wrapping_add((u[3] % 41) << 52)
            .wrapping_sub(20_u64 << 52);
    }
    (y, x)
}

struct Vectors {
    header: BTreeMap<String, String>,
    explicit1: BTreeMap<String, Vec<(u64, u64)>>,
    explicit2: Vec<[u64; 3]>,
    digests: BTreeMap<String, Vec<(u64, u64, u64)>>,
}

fn load() -> Vectors {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/glibc_2_39/glibc_trig_vectors.txt");
    let raw = fs::read_to_string(&path).expect("read glibc_trig_vectors.txt");
    let mut v = Vectors {
        header: BTreeMap::new(),
        explicit1: BTreeMap::new(),
        explicit2: Vec::new(),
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
        match (section.0.as_str(), section.1.as_str()) {
            ("atan2", "explicit") => {
                v.explicit2.push([hex(f[0]), hex(f[1]), hex(f[2])]);
            }
            (name, "explicit") => v
                .explicit1
                .entry(name.to_string())
                .or_default()
                .push((hex(f[0]), hex(f[1]))),
            (name, "digest") => {
                v.digests.entry(name.to_string()).or_default().push((
                    f[0].parse().expect("chunk"),
                    f[1].parse().expect("count"),
                    hex(f[2]),
                ));
            }
            other => panic!("line outside a section ({other:?}): {line}"),
        }
    }
    v
}

fn eval1(name: &str, x: f64) -> f64 {
    match name {
        "sin" => glibc::sin(x),
        "cos" => glibc::cos(x),
        "tan" => glibc::tan(x),
        "atan" => glibc::atan(x),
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

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

fn fnv(mut h: u64, y: u64) -> u64 {
    for byte in y.to_le_bytes() {
        h ^= u64::from(byte);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[test]
fn test_vector_file_records_glibc_2_39_fma_host_provenance() {
    let v = load();
    assert_eq!(v.header["glibc_version"], "2.39 (stable)");
    assert!(v.header["host"].starts_with("x86_64 Linux"));
    assert!(v.header["host"].contains("GLIBC 2.39"));
    assert_eq!(
        v.header["cpu_path"],
        "FMA+AVX2 (ifunc selects __sin_fma, __cos_fma, __tan_fma, \
         __atan_fma, __ieee754_atan2_fma)"
    );
    assert_eq!(header_u64(&v, "seed"), 0x2604_0100_0000_1301);
    assert_eq!(header_u64(&v, "count"), 10_000_000);
}

#[test]
fn test_glibc_single_argument_trig_match_host_explicit_vectors_bit_for_bit() {
    let v = load();
    for name in ["sin", "cos", "tan", "atan"] {
        let rows = &v.explicit1[name];
        assert_eq!(rows.len(), 46 + 4_096, "{name} explicit rows");
        let mut mismatches = Vec::new();
        for &(x, want) in rows {
            let got = eval1(name, f64::from_bits(x)).to_bits();
            if got != want {
                mismatches
                    .push(format!("{x:016X}: want {want:016X} got {got:016X}"));
            }
        }
        assert!(mismatches.is_empty(), "{name}: {mismatches:?}");
    }
}

#[test]
fn test_glibc_atan2_matches_host_explicit_vectors_bit_for_bit() {
    let v = load();
    assert_eq!(v.explicit2.len(), 46 * 46 + 4_096, "atan2 explicit rows");
    let mut mismatches = Vec::new();
    for &[y, x, want] in &v.explicit2 {
        let got = glibc::atan2(f64::from_bits(y), f64::from_bits(x)).to_bits();
        if got != want {
            mismatches.push(format!(
                "y={y:016X} x={x:016X}: want {want:016X} got {got:016X}"
            ));
        }
    }
    assert!(mismatches.is_empty(), "atan2: {mismatches:?}");
}

#[test]
#[allow(clippy::many_single_char_names)]
fn test_glibc_trig_match_host_digests_over_ten_million_seeded_inputs() {
    let v = load();
    let seed = header_u64(&v, "seed");
    let count = header_u64(&v, "count");
    let chunk = header_u64(&v, "chunk");
    for name in ["sin", "cos", "tan", "atan", "atan2"] {
        let want = &v.digests[name];
        assert_eq!(want.len() as u64, count / chunk, "{name} digest chunks");
        let mut rng = SplitMix64(seed);
        let mut h = 0_u64;
        let mut got = Vec::new();
        for i in 0..count {
            if i % chunk == 0 {
                h = FNV_OFFSET;
            }
            let y = if name == "atan2" {
                let u = [rng.next(), rng.next(), rng.next(), rng.next()];
                let (y, x) = in2(i, u);
                glibc::atan2(f64::from_bits(y), f64::from_bits(x))
            } else {
                let u = rng.next();
                let e = rng.next();
                eval1(name, f64::from_bits(in1(i, u, e)))
            };
            h = fnv(h, y.to_bits());
            if i % chunk == chunk - 1 {
                got.push((i / chunk, chunk, h));
            }
        }
        assert_eq!(&got, want, "{name}: chunk digests differ from host glibc");
    }
}

#[test]
fn test_glibc_trig_return_documented_special_values() {
    let nan = 0xfff8_0000_0000_0000_u64;
    let inf = f64::INFINITY;
    for f in [glibc::sin, glibc::cos, glibc::tan] {
        assert_eq!(f(inf).to_bits(), nan);
        assert_eq!(f(-inf).to_bits(), nan);
        let snan = f64::from_bits(0xfff0_0000_0000_0001);
        assert_eq!(f(snan).to_bits(), 0xfff8_0000_0000_0001);
    }
    assert_eq!(glibc::sin(-0.0).to_bits(), (-0.0_f64).to_bits());
    assert_eq!(glibc::cos(-0.0), 1.0);
    assert_eq!(glibc::tan(-0.0).to_bits(), (-0.0_f64).to_bits());
    assert_eq!(glibc::atan(-0.0).to_bits(), (-0.0_f64).to_bits());
    assert_eq!(glibc::atan(inf).to_bits(), 0x3ff9_21fb_5444_2d18);
    assert_eq!(glibc::atan(-inf).to_bits(), 0xbff9_21fb_5444_2d18);
    assert_eq!(glibc::atan2(0.0, -0.0).to_bits(), 0x4009_21fb_5444_2d18);
    assert_eq!(glibc::atan2(-0.0, -1.0).to_bits(), 0xc009_21fb_5444_2d18);
    assert_eq!(glibc::atan2(inf, inf).to_bits(), 0x3fe9_21fb_5444_2d18);
    assert_eq!(glibc::atan2(-inf, -inf).to_bits(), 0xc002_d97c_7f33_21d2);
}

#[test]
fn test_intrinsic_trig_route_to_glibc_transcription_in_default_strict_mode() {
    let mut rng = SplitMix64(0x1301);
    for i in 0..100_000 {
        let u = [rng.next(), rng.next(), rng.next(), rng.next()];
        let x = f64::from_bits(in1(i, u[0], u[1]));
        let (y2, x2) = in2(i, u);
        let (y2, x2) = (f64::from_bits(y2), f64::from_bits(x2));
        assert_eq!(libm_sin(x).to_bits(), glibc::sin(x).to_bits());
        assert_eq!(libm_cos(x).to_bits(), glibc::cos(x).to_bits());
        assert_eq!(libm_tan(x).to_bits(), glibc::tan(x).to_bits());
        assert_eq!(libm_atan(x).to_bits(), glibc::atan(x).to_bits());
        assert_eq!(
            libm_atan2(y2, x2).to_bits(),
            glibc::atan2(y2, x2).to_bits()
        );
    }
}
