// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit checks of `spyres_math::glibc::{sincos, log1p, clog, cexp,
//! cpow}` against host glibc 2.39 values recorded on `x86_64` Linux with FMA
//! and AVX2 (`#1301`).
//!
//! The expected values are in `tests/data/glibc_2_39/glibc_cpow_vectors.txt`,
//! written by `tests/data/glibc_2_39/gen_glibc_cpow_vectors.c`, so these tests
//! do not call the platform libm and run unchanged on `aarch64`. The file
//! holds explicit input/output rows (edge cases and the first 4,096 inputs of
//! the seeded stream) and FNV-1a digests of the outputs over 10,000,000 stream
//! inputs per function, which the tests regenerate from the recorded seed.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use spyres_math::{
    glibc, libm_cexp, libm_clog, libm_cpow, libm_log1p, libm_sincos,
};

const SIGN: u64 = 0x8000_0000_0000_0000;
const MANT: u64 = 0x000f_ffff_ffff_ffff;
const EXPM: u64 = 0x7ff0_0000_0000_0000;
const PIO2: u64 = 0x3ff9_21fb_5444_2d18;
const TWO52: u64 = 0x4330_0000_0000_0000;

/// Region boundaries, as `TH[]` in `gen_glibc_cpow_vectors.c`.
const TH: [u64; 24] = [
    0x3fc0_20c4_9ba5_e354,
    0x3feb_6000_8637_bd06,
    0x4003_68fd_9fd3_6f7e,
    0x4199_21fb_3800_0000,
    0x3e40_0000_0000_0000,
    0x3e50_0000_0000_0000,
    0x0010_0000_0000_0000,
    0x0020_0000_0000_0000,
    0x3c90_0000_0000_0000,
    0x3ca0_0000_0000_0000,
    0x3cb0_0000_0000_0000,
    0x3e20_0000_0000_0000,
    0x3fe0_0000_0000_0000,
    0x3ff0_0000_0000_0000,
    0x4000_0000_0000_0000,
    0x3fda_827a_0000_0000,
    0xbfd2_bec3_0000_0000,
    0x4340_0000_0000_0000,
    0x4086_2800_0000_0000,
    0x4086_33ce_8fb9_f87e,
    0x7fdf_ffff_ffff_ffff,
    0x7fef_ffff_ffff_ffff,
    0x3fe6_a09e_667f_3bcd,
    0x3ff6_a09e_667f_3bcd,
];

/// The `E` table of `cin()` class 9.
const CIN_EDGE: [u64; 12] = [
    0x0000_0000_0000_0000,
    0x8000_0000_0000_0000,
    0x3ff0_0000_0000_0000,
    0xbff0_0000_0000_0000,
    0x7ff0_0000_0000_0000,
    0xfff0_0000_0000_0000,
    0x7ff8_0000_0000_0013,
    0xfff8_0000_0000_0013,
    0x7ff0_0000_0000_0001,
    0x7fef_ffff_ffff_ffff,
    0x0000_0000_0000_0001,
    0x4008_0000_0000_0000,
];

/// `SplitMix64`, as `splitmix64()` in `gen_glibc_cpow_vectors.c`.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn draws(&mut self) -> [u64; 8] {
        let mut u = [0; 8];
        for w in &mut u {
            *w = self.next();
        }
        u
    }
}

/// `rint52()` in `gen_glibc_cpow_vectors.c`: ties-to-even integer via
/// `x + 2^52`.
fn rint52(x: f64) -> f64 {
    let t = f64::from_bits(TWO52 | (x.to_bits() & SIGN));
    if (x.to_bits() & !SIGN) >= TWO52 {
        return x;
    }
    (x + t) - t
}

/// Scalar input class `c % 12`, as `in1()`.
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

/// `unit()`: the top 53 bits of `u` times `2^-53`.
#[allow(clippy::cast_precision_loss)]
fn unit(u: u64) -> f64 {
    (u >> 11) as f64 * f64::from_bits(0x3ca0_0000_0000_0000)
}

/// `log1p_in()`.
fn log1p_in(i: u64, u: &[u64; 8]) -> u64 {
    if !i.is_multiple_of(4) {
        return in1(i, u[0], u[1]);
    }
    let base = if u[0] & 1 == 1 {
        let m = (u[1] % 130) + 1023 - 62;
        f64::from_bits(m << 52) - 1.0
    } else {
        let j = (u[1] / 130) % 53 + 1;
        -(1.0 - f64::from_bits((1023 - j) << 52))
    };
    base.to_bits().wrapping_add(u[2] % 81).wrapping_sub(40)
}

/// `cin()`: the complex input `(re, im)` for stream index `i`.
fn cin(i: u64, u: &[u64]) -> (u64, u64) {
    let sg = u[0] & SIGN;
    let sg2 = u[1] & SIGN;
    match i % 10 {
        0 | 1 => (in1(i, u[0], u[1]), in1(i + 1 + u[3] % 11, u[2], u[3])),
        2 => (
            (unit(u[0]) * 8.0 - 4.0).to_bits(),
            (unit(u[1]) * 8.0 - 4.0).to_bits(),
        ),
        3 => (
            sg | ((0x3fe + u[1] % 2) << 52) | (u[2] & MANT),
            sg2 | ((0x3fb + u[3] % 5) << 52) | (u[2] >> 12),
        ),
        4 => (
            sg | (0x3fe_u64 << 52) | (u[2] & MANT),
            sg2 | ((0x3fd + u[3] % 2) << 52) | (u[3] >> 12),
        ),
        5 => (
            ((unit(u[0]) - 0.5) * 1500.0).to_bits(),
            in1(i + u[3] % 12, u[2], u[3]),
        ),
        6 => (
            sg | (0x3ff_u64 << 52) | (u[2] & MANT),
            sg2 | ((0x3b0 + u[3] % 0x50) << 52) | (u[3] >> 12),
        ),
        7 => {
            let e1 = if u[1] & 1 == 1 {
                u[2] % 60
            } else {
                0x7fe - u[2] % 60
            };
            let e2 = if u[1] & 2 == 2 {
                u[3] % 60
            } else {
                0x7fe - u[3] % 60
            };
            (
                sg | (e1 << 52) | (u[0] >> 12),
                sg2 | (e2 << 52) | (u[2] >> 12),
            )
        }
        8 => (
            in1(i + u[2] % 12, u[0], u[1]),
            (unit(u[3]) * 20.0 - 10.0).to_bits(),
        ),
        _ => (
            CIN_EDGE[usize::try_from(u[0] % 12).expect("index")],
            CIN_EDGE[usize::try_from(u[1] % 12).expect("index")],
        ),
    }
}

/// `cexpo()`: the `cpow` exponent.
fn cexpo(i: u64, u: &[u64]) -> (u64, u64) {
    if i.is_multiple_of(3) {
        cin(i + 2, u)
    } else {
        (
            (unit(u[0]) * 20.0 - 10.0).to_bits(),
            (unit(u[1]) * 20.0 - 10.0).to_bits(),
        )
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Log1p,
    Sincos,
    Clog,
    Cexp,
    Cpow,
}

impl Kind {
    const ALL: [Self; 5] = [
        Self::Log1p,
        Self::Sincos,
        Self::Clog,
        Self::Cexp,
        Self::Cpow,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Log1p => "log1p",
            Self::Sincos => "sincos",
            Self::Clog => "clog",
            Self::Cexp => "cexp",
            Self::Cpow => "cpow",
        }
    }

    /// Number of input words.
    fn n_in(self) -> usize {
        match self {
            Self::Log1p | Self::Sincos => 1,
            Self::Clog | Self::Cexp => 2,
            Self::Cpow => 4,
        }
    }

    /// Output words from the glibc transcription.
    fn eval(self, w: &[u64]) -> Vec<u64> {
        let f = f64::from_bits;
        match self {
            Self::Log1p => vec![glibc::log1p(f(w[0])).to_bits()],
            Self::Sincos => {
                let (s, c) = glibc::sincos(f(w[0]));
                vec![s.to_bits(), c.to_bits()]
            }
            Self::Clog => {
                let (r, i) = glibc::clog(f(w[0]), f(w[1]));
                vec![r.to_bits(), i.to_bits()]
            }
            Self::Cexp => {
                let (r, i) = glibc::cexp(f(w[0]), f(w[1]));
                vec![r.to_bits(), i.to_bits()]
            }
            Self::Cpow => {
                let (r, i) =
                    glibc::cpow((f(w[0]), f(w[1])), (f(w[2]), f(w[3])));
                vec![r.to_bits(), i.to_bits()]
            }
        }
    }

    /// Stream element `i` from its eight draws.
    fn stream_in(self, i: u64, u: &[u64; 8]) -> Vec<u64> {
        match self {
            Self::Log1p => vec![log1p_in(i, u)],
            Self::Sincos => vec![in1(i, u[0], u[1])],
            Self::Clog | Self::Cexp => {
                let (re, im) = cin(i, &u[..4]);
                vec![re, im]
            }
            Self::Cpow => {
                let (re, im) = cin(i, &u[..4]);
                let (cr, ci) = cexpo(i, &u[4..]);
                vec![re, im, cr, ci]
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
        .join("tests/data/glibc_2_39/glibc_cpow_vectors.txt");
    let raw = fs::read_to_string(&path).expect("read glibc_cpow_vectors.txt");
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
        match (section.0.as_str(), section.1.as_str()) {
            (name, "explicit") => v
                .explicit
                .entry(name.to_string())
                .or_default()
                .push(f.iter().map(|s| hex(s)).collect()),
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

/// Number of edge rows of each section (`N_EDGE` = 46, `N_EDGE_P` = 9) plus
/// the 4,096 explicit stream rows.
fn expected_rows(k: Kind) -> usize {
    4_096
        + match k {
            Kind::Log1p | Kind::Sincos => 46,
            Kind::Clog | Kind::Cexp => 46 * 46,
            Kind::Cpow => 9 * 9 * 9 * 9,
        }
}

#[test]
fn test_vector_file_records_glibc_2_39_fma_host_provenance() {
    let v = load();
    assert_eq!(v.header["glibc_version"], "2.39 (stable)");
    assert!(v.header["host"].starts_with("x86_64 Linux"));
    assert!(v.header["host"].contains("GLIBC 2.39"));
    assert_eq!(
        v.header["cpu_path"],
        "FMA+AVX2 (ifunc selects __sincos_fma, __log1p_fma, __exp_fma, \
         __log_fma, __ieee754_atan2_fma)"
    );
    assert_eq!(header_u64(&v, "seed"), 0x2604_0100_0000_1302);
    assert_eq!(header_u64(&v, "count"), 10_000_000);
}

#[test]
fn test_glibc_complex_and_sincos_match_host_explicit_rows_bit_for_bit() {
    let v = load();
    for k in Kind::ALL {
        let rows = &v.explicit[k.name()];
        assert_eq!(rows.len(), expected_rows(k), "{} explicit rows", k.name());
        let n_in = k.n_in();
        let mut mismatches = Vec::new();
        for row in rows {
            let got = k.eval(&row[..n_in]);
            if got != row[n_in..] {
                mismatches.push(format!(
                    "{:016X?}: want {:016X?} got {got:016X?}",
                    &row[..n_in],
                    &row[n_in..]
                ));
            }
        }
        assert!(
            mismatches.is_empty(),
            "{}: {} rows differ, first {:?}",
            k.name(),
            mismatches.len(),
            &mismatches[..mismatches.len().min(5)]
        );
    }
}

#[test]
fn test_explicit_stream_rows_regenerate_from_the_recorded_seed() {
    let v = load();
    for k in Kind::ALL {
        let rows = &v.explicit[k.name()];
        let n_edge = expected_rows(k) - 4_096;
        let mut rng = SplitMix64(header_u64(&v, "seed"));
        for (i, row) in rows[n_edge..].iter().enumerate() {
            let i = i as u64;
            let w = k.stream_in(i, &rng.draws());
            assert_eq!(
                &row[..k.n_in()],
                &w[..],
                "{} stream input {i}",
                k.name()
            );
        }
    }
}

#[test]
fn test_glibc_complex_and_sincos_match_host_digests_over_ten_million_inputs() {
    let v = load();
    let seed = header_u64(&v, "seed");
    let count = header_u64(&v, "count");
    let chunk = header_u64(&v, "chunk");
    for k in Kind::ALL {
        let want = &v.digests[k.name()];
        assert_eq!(want.len() as u64, count / chunk, "{} chunks", k.name());
        let mut rng = SplitMix64(seed);
        let mut h = 0_u64;
        let mut got = Vec::new();
        for i in 0..count {
            if i % chunk == 0 {
                h = FNV_OFFSET;
            }
            let w = k.stream_in(i, &rng.draws());
            for y in k.eval(&w) {
                h = fnv(h, y);
            }
            if i % chunk == chunk - 1 {
                got.push((i / chunk, chunk, h));
            }
        }
        assert_eq!(&got, want, "{}: chunk digests differ from host", k.name());
    }
}

#[test]
fn test_glibc_complex_return_documented_special_values() {
    let nan = f64::NAN.to_bits() & !SIGN;
    let default_nan = 0xfff8_0000_0000_0000_u64;
    let inf = f64::INFINITY;
    // log1p
    assert_eq!(glibc::log1p(-1.0), f64::NEG_INFINITY);
    assert_eq!(glibc::log1p(-2.0).to_bits(), default_nan);
    assert_eq!(glibc::log1p(inf), inf);
    assert_eq!(glibc::log1p(-0.0).to_bits(), (-0.0_f64).to_bits());
    // sincos
    let (s, c) = glibc::sincos(inf);
    assert_eq!((s.to_bits(), c.to_bits()), (default_nan, default_nan));
    let (s, c) = glibc::sincos(-0.0);
    assert_eq!((s.to_bits(), c), ((-0.0_f64).to_bits(), 1.0));
    // clog of zero: -inf real part, the sign of the argument in the imaginary
    // part.
    let (r, i) = glibc::clog(-0.0, 0.0);
    assert_eq!((r, i.to_bits()), (f64::NEG_INFINITY, 0x4009_21fb_5444_2d18));
    let (r, i) = glibc::clog(0.0, -0.0);
    assert_eq!((r, i.to_bits()), (f64::NEG_INFINITY, (-0.0_f64).to_bits()));
    // clog with a NaN part is a positive quiet NaN, or +inf if the other part
    // is infinite.
    let (r, i) = glibc::clog(f64::NAN, 1.0);
    assert_eq!((r.to_bits(), i.to_bits()), (nan, nan));
    let (r, i) = glibc::clog(f64::NAN, inf);
    assert_eq!((r, i.to_bits()), (inf, nan));
    // cexp
    let (r, i) = glibc::cexp(0.0, 0.0);
    assert_eq!((r, i.to_bits()), (1.0, 0.0_f64.to_bits()));
    let (r, i) = glibc::cexp(f64::NEG_INFINITY, 1.0);
    assert_eq!(
        (r.to_bits(), i.to_bits()),
        (0.0_f64.to_bits(), 0.0_f64.to_bits())
    );
    let (r, i) = glibc::cexp(1.0, inf);
    assert_eq!((r.to_bits(), i.to_bits()), (nan, nan));
    // cpow: 1 ** c = exp (c * 0) = 1, and x ** 0 = 1.
    let (r, i) = glibc::cpow((1.0, 0.0), (2.5, -1.5));
    assert_eq!((r, i), (1.0, 0.0));
    let (r, i) = glibc::cpow((3.0, 4.0), (0.0, 0.0));
    assert_eq!((r, i), (1.0, 0.0));
}

#[test]
#[allow(clippy::many_single_char_names)]
fn test_libm_wrappers_route_to_glibc_transcription_in_default_strict_mode() {
    let mut rng = SplitMix64(0x1302);
    for i in 0..100_000_u64 {
        let u = rng.draws();
        let x = f64::from_bits(in1(i, u[0], u[1]));
        assert_eq!(libm_log1p(x).to_bits(), glibc::log1p(x).to_bits());
        let (s, c) = libm_sincos(x);
        let (gs, gc) = glibc::sincos(x);
        assert_eq!((s.to_bits(), c.to_bits()), (gs.to_bits(), gc.to_bits()));
        let (re, im) = cin(i, &u[..4]);
        let (re, im) = (f64::from_bits(re), f64::from_bits(im));
        let (a, b) = libm_clog(re, im);
        let (ga, gb) = glibc::clog(re, im);
        assert_eq!((a.to_bits(), b.to_bits()), (ga.to_bits(), gb.to_bits()));
        let (a, b) = libm_cexp(re, im);
        let (ga, gb) = glibc::cexp(re, im);
        assert_eq!((a.to_bits(), b.to_bits()), (ga.to_bits(), gb.to_bits()));
        let (cr, ci) = cexpo(i, &u[4..]);
        let c = (f64::from_bits(cr), f64::from_bits(ci));
        let (a, b) = libm_cpow((re, im), c);
        let (ga, gb) = glibc::cpow((re, im), c);
        assert_eq!((a.to_bits(), b.to_bits()), (ga.to_bits(), gb.to_bits()));
    }
}
