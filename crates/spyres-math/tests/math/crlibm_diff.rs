// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit differential oracle comparing pure-Rust `spyres_math::crlibm`
//! against vendored INRIA `crlibm 1.0beta4` C (`spyres_crlibm_sys`).

use spyres_math::crlibm;

const X86_DEFAULT_NAN: u64 = 0xFFF8_0000_0000_0000;

/// Normalizes a NaN created from non-NaN inputs to `x86_64` default NaN
/// (`#165`), matching `main`'s C oracle wrapper rule across architectures.
fn x86_nan(args_nan: bool, r: f64) -> f64 {
    if r.is_nan() && !args_nan {
        f64::from_bits(X86_DEFAULT_NAN)
    } else {
        r
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_uniform_f64_bits(&mut self) -> u64 {
        let sign = (self.next_u64() & 1) << 63;
        let exp = (self.next_u64() % 2048) << 52;
        let mant = self.next_u64() & 0x000f_ffff_ffff_ffff;
        sign | exp | mant
    }

    fn next_range(&mut self, lo: f64, hi: f64) -> f64 {
        let hi_bits = f64::from((self.next_u64() >> 40) as u32);
        let lo_bits = f64::from(((self.next_u64() >> 11) & 0x1fff_ffff) as u32);
        let u = (hi_bits * f64::from(1_u32 << 29) + lo_bits)
            * f64::from_bits(0x3ca0_0000_0000_0000);
        lo + u * (hi - lo)
    }
}

fn unary_special_and_edge_inputs() -> Vec<f64> {
    let mut vals = vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        2.0,
        -2.0,
        0.5,
        -0.5,
        0.25,
        -0.25,
        10.0,
        -10.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        f64::MAX,
        -f64::MAX,
        f64::from_bits(1),
        f64::from_bits(0x8000_0000_0000_0001),
        f64::from_bits(0x000f_ffff_ffff_ffff),
        f64::from_bits(0x800f_ffff_ffff_ffff),
        // Quiet and signaling NaNs with distinct payloads.
        f64::from_bits(0x7ff8_0000_0000_0000),
        f64::from_bits(0xfff8_0000_0000_0000),
        f64::from_bits(0x7ff8_0000_0000_1234),
        f64::from_bits(0xfff8_0000_0000_5678),
        f64::from_bits(0x7ff4_0000_0000_0000),
        f64::from_bits(0xfff4_0000_0000_0001),
        // Domain / overflow / underflow boundary neighborhoods (+/- 1 ULP).
        709.782_712_893_384,
        -708.396_418_532_264_1,
        -745.133_219_101_941_2,
        -37.429_947_750_237_05,
        f64::from_bits(0x3c90_0000_0000_0000),
        f64::from_bits(0xbc90_0000_0000_0000),
        f64::from_bits(0x3fd0_0000_0000_0000),
        f64::from_bits(0xbfd0_0000_0000_0000),
        // Known hard-to-round / accurate-phase inputs (exp, log, expm1, log1p).
        f64::from_bits(0x3fee_d0c7_087a_8992),
        f64::from_bits(0x4086_232b_0000_0000),
        f64::from_bits(0xc086_232b_0000_0000),
        f64::from_bits(0xc086_2e42_fefa_39ef),
        f64::from_bits(0xc087_4910_d52d_3052),
        f64::from_bits(0x3fe6_2e42_fefa_39ef),
        f64::from_bits(0x3ff0_0000_0000_0001),
        f64::from_bits(0x3fef_ffff_ffff_ffff),
        f64::from_bits(0x4024_0000_0000_0000),
        f64::from_bits(0x4059_0000_0000_0000),
        f64::from_bits(0x409f_4000_0000_0000),
        f64::from_bits(0x3cb0_0000_0000_0000),
        f64::from_bits(0xbf70_0000_0000_0000),
        // Lefevre / Ziv Table-Maker's Dilemma hard-to-round points.
        f64::from_bits(0xbf16_ac4b_5725_a27b),
        f64::from_bits(0xc04b_7f78_af7f_c091),
        f64::from_bits(0x4019_5e89_a975_5e36),
        f64::from_bits(0x3ff0_0000_0000_0002),
        f64::from_bits(0x3fe0_0000_0000_0000),
        f64::from_bits(0x4044_0000_0000_0000),
    ];

    let anchors = [
        0.0_f64,
        1.0,
        -1.0,
        0.25,
        -0.25,
        2.0,
        10.0,
        100.0,
        709.782_712_893_384,
        -708.396_418_532_264_1,
        -745.133_219_101_941_2,
        f64::MIN_POSITIVE,
    ];
    for a in anchors {
        let bits = a.to_bits();
        for delta in [-2_i64, -1, 1, 2] {
            let shifted =
                bits.cast_signed().wrapping_add(delta).cast_unsigned();
            vals.push(f64::from_bits(shifted));
        }
    }
    vals
}

fn check_unary(
    name: &str,
    rust_fn: fn(f64) -> f64,
    c_fn: fn(f64) -> f64,
    extra: &[f64],
    seed: u64,
) {
    let mut rng = SplitMix64(seed);

    for &x in &unary_special_and_edge_inputs() {
        let r = rust_fn(x);
        let c = x86_nan(x.is_nan(), c_fn(x));
        assert_eq!(
            r.to_bits(),
            c.to_bits(),
            "{name} special mismatch on x={x:?} ({:#018x}): rust={:#018x} c={:#018x}",
            x.to_bits(),
            r.to_bits(),
            c.to_bits()
        );
    }

    for &x in extra {
        let r = rust_fn(x);
        let c = x86_nan(x.is_nan(), c_fn(x));
        assert_eq!(
            r.to_bits(),
            c.to_bits(),
            "{name} extra mismatch on x={x:?} ({:#018x}): rust={:#018x} c={:#018x}",
            x.to_bits(),
            r.to_bits(),
            c.to_bits()
        );
    }

    for i in 0..100_000_usize {
        let x = match i % 5 {
            0 => f64::from_bits(rng.next_uniform_f64_bits()),
            1 => rng.next_range(-750.0, 750.0),
            2 => rng.next_range(0.0, 100.0),
            3 => rng.next_range(-1.0, 1.0),
            _ => {
                let exp_bits = (rng.next_u64() % 2046 + 1) << 52;
                let sign = (rng.next_u64() & 1) << 63;
                let mant = rng.next_u64() & 0x000f_ffff_ffff_ffff;
                f64::from_bits(sign | exp_bits | mant)
            }
        };
        let r = rust_fn(x);
        let c = x86_nan(x.is_nan(), c_fn(x));
        assert_eq!(
            r.to_bits(),
            c.to_bits(),
            "{name} sweep mismatch at i={i} x={x:?} ({:#018x}): rust={:#018x} c={:#018x}",
            x.to_bits(),
            r.to_bits(),
            c.to_bits()
        );
    }
}

#[test]
fn test_crlibm_diff_init_and_exp_family() {
    assert_eq!(crlibm::crlibm_init(), 0);
    // Include hard-to-round / subnormal / accurate-phase exp cases.
    let exp_tmd = [
        -745.133_219_101_941_1,
        -744.440_071_921_381_3,
        -708.396_418_532_264_1,
        f64::from_bits(0xc086_232b_1234_5678),
        f64::from_bits(0xc087_4000_0000_0001),
        f64::from_bits(0x3f8f_ffff_ffff_ffff),
        f64::from_bits(0x3fe6_2e42_fefa_39ef),
        f64::from_bits(0x4086_2e42_fefa_39ef),
    ];
    check_unary(
        "exp_rn",
        crlibm::exp_rn,
        spyres_crlibm_sys::exp_rn,
        &exp_tmd,
        0x1001,
    );
    check_unary(
        "exp_rd",
        crlibm::exp_rd,
        spyres_crlibm_sys::exp_rd,
        &exp_tmd,
        0x1002,
    );
    let expm1_tmd = [
        f64::from_bits(0x3c90_0000_0000_0001),
        f64::from_bits(0xbc90_0000_0000_0001),
        f64::from_bits(0x3fa0_0000_0000_0000),
        f64::from_bits(0xbfa0_0000_0000_0000),
        f64::from_bits(0x3fe6_2e42_fefa_39ef),
        f64::from_bits(0xbfe6_2e42_fefa_39ef),
        -37.429_947_750_237_04,
        -37.429_947_750_237_05,
    ];
    check_unary(
        "expm1_rz",
        crlibm::expm1_rz,
        spyres_crlibm_sys::expm1_rz,
        &expm1_tmd,
        0x1003,
    );
}

#[test]
fn test_crlibm_diff_log_family() {
    let mut log_extra = vec![
        1.0,
        2.0,
        4.0,
        8.0,
        0.5,
        0.25,
        10.0,
        100.0,
        1000.0,
        1e10,
        1e20,
        1e-10,
        0.1,
        0.01,
        f64::from_bits(0x3ff0_0000_0000_0001),
        f64::from_bits(0x3fef_ffff_ffff_ffff),
        f64::from_bits(0x3fec_87b2_e8d2_1e1b),
    ];
    // Powers of 10 exercise exact double outcomes & unfiltered rounding in log10.
    let mut p10 = 1.0_f64;
    for _ in 0..23 {
        log_extra.push(p10);
        p10 *= 10.0;
    }

    check_unary(
        "log_rn",
        crlibm::log_rn,
        spyres_crlibm_sys::log_rn,
        &log_extra,
        0x2001,
    );
    check_unary(
        "log_rz",
        crlibm::log_rz,
        spyres_crlibm_sys::log_rz,
        &log_extra,
        0x2002,
    );
    check_unary(
        "log2_rz",
        crlibm::log2_rz,
        spyres_crlibm_sys::log2_rz,
        &log_extra,
        0x2003,
    );
    check_unary(
        "log10_rn",
        crlibm::log10_rn,
        spyres_crlibm_sys::log10_rn,
        &log_extra,
        0x2004,
    );
    check_unary(
        "log10_rz",
        crlibm::log10_rz,
        spyres_crlibm_sys::log10_rz,
        &log_extra,
        0x2005,
    );

    let mut log1p_extra = log_extra;
    let mut ten_pos = 1.0_f64;
    let mut ten_neg = 1.0_f64;
    for _ in 0..=12 {
        log1p_extra.push(ten_pos - 1.0);
        log1p_extra.push(ten_neg - 1.0);
        ten_pos *= 10.0;
        ten_neg *= 0.1;
    }
    log1p_extra.extend([
        -1.0,
        f64::from_bits(0xbfef_ffff_ffff_ffff),
        f64::from_bits(0xbff0_0000_0000_0001),
        f64::from_bits(0xbf70_0000_0000_0000),
        f64::from_bits(0x3f70_0000_0000_0000),
    ]);
    check_unary(
        "log1p_rz",
        crlibm::log1p_rz,
        spyres_crlibm_sys::log1p_rz,
        &log1p_extra,
        0x2006,
    );
}

fn pow_special_vals() -> [f64; 37] {
    [
        0.0,
        -0.0,
        1.0,
        -1.0,
        2.0,
        -2.0,
        3.0,
        -3.0,
        4.0,
        -4.0,
        0.5,
        -0.5,
        1.5,
        -1.5,
        0.25,
        -0.25,
        10.0,
        -10.0,
        35.0,
        36.0,
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        f64::from_bits(1),
        f64::from_bits(0x8000_0000_0000_0001),
        f64::MAX,
        -f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::from_bits(0x7ff8_0000_0000_1234),
        f64::from_bits(0xfff8_0000_0000_5678),
        f64::from_bits(0x7ff4_0000_0000_0000),
        f64::from_bits(0xfff4_0000_0000_0001),
        4_503_599_627_370_496.0,
        4_503_599_627_370_497.0,
        9_007_199_254_740_992.0,
        f64::from_bits(0x3fef_ffff_ffff_ffff),
        f64::from_bits(0x3ff0_0000_0000_0001),
    ]
}

#[test]
fn test_crlibm_diff_pow_rn() {
    let special_vals = pow_special_vals();

    for &x in &special_vals {
        for &y in &special_vals {
            let r = crlibm::pow_rn(x, y);
            let c = x86_nan(
                x.is_nan() || y.is_nan(),
                spyres_crlibm_sys::pow_rn(x, y),
            );
            assert_eq!(
                r.to_bits(),
                c.to_bits(),
                "pow_rn matrix mismatch on x={x:?} ({:#018x}) y={y:?} ({:#018x}): rust={:#018x} c={:#018x}",
                x.to_bits(),
                y.to_bits(),
                r.to_bits(),
                c.to_bits()
            );
        }
    }

    // Known pow_rn accurate-phase / midpoint / exact-case pairs from MESA/crlibm.
    let hard_pairs = [
        (0.5, -0.5),
        (1.25, 0.5),
        (2.0, -1074.0),
        (2.0, -1075.0),
        (2.0, 1023.0),
        (2.0, 1024.0),
        (
            1.0 + f64::from_bits(0x3cb0_0000_0000_0000),
            f64::from_bits(0x4320_0000_0000_0000),
        ),
        (1.000_000_1, 100_000.0),
        (f64::from_bits(0x4004_0000_0000_0000), 1.5),
        (f64::from_bits(0x4014_0000_0000_0000), 0.25),
        (f64::from_bits(0x3fd0_0000_0000_0000), 537.5),
        // Cases triggering `pow_exact_rn` midpoint & subnormal branches.
        (f64::from_bits(0x4008_0000_0000_0000), 0.5),
        (f64::from_bits(0x3ff6_a09e_667f_3bcd), 2.0),
        (f64::from_bits(0x0010_0000_0000_0000), 1.050_2),
        (f64::from_bits(0x3ff0_0000_0000_0001), 0.5),
    ];
    for &(x, y) in &hard_pairs {
        let r = crlibm::pow_rn(x, y);
        let c =
            x86_nan(x.is_nan() || y.is_nan(), spyres_crlibm_sys::pow_rn(x, y));
        assert_eq!(
            r.to_bits(),
            c.to_bits(),
            "pow_rn hard pair mismatch x={x:?} y={y:?}"
        );
    }

    let mut rng = SplitMix64(0x3001);
    for i in 0..200_000_usize {
        let (x, y) = match i % 5 {
            0 => (rng.next_range(0.01, 100.0), rng.next_range(-100.0, 100.0)),
            1 => (rng.next_range(0.99, 1.01), rng.next_range(-1e5, 1e5)),
            2 => (
                f64::from_bits(rng.next_uniform_f64_bits()),
                rng.next_range(-20.0, 20.0),
            ),
            3 => (
                rng.next_range(-50.0, 50.0),
                f64::from((rng.next_u64() % 41) as u32) - 20.0,
            ),
            _ => (
                f64::from_bits(rng.next_uniform_f64_bits()),
                f64::from_bits(rng.next_uniform_f64_bits()),
            ),
        };
        let r = crlibm::pow_rn(x, y);
        let c =
            x86_nan(x.is_nan() || y.is_nan(), spyres_crlibm_sys::pow_rn(x, y));
        assert_eq!(
            r.to_bits(),
            c.to_bits(),
            "pow_rn sweep mismatch at i={i} x={x:?} ({:#018x}) y={y:?} ({:#018x}): rust={:#018x} c={:#018x}",
            x.to_bits(),
            y.to_bits(),
            r.to_bits(),
            c.to_bits()
        );
    }
}

#[test]
fn test_crlibm_diff_trig_family() {
    let mut rng = SplitMix64(0x4000);
    let mut trig_extra = vec![
        // Small boundary thresholds around 2^-27 .. pi/512 .. pi/4
        f64::from_bits(0x3e4f_fffd_ffff_ffff),
        f64::from_bits(0x3e4f_fffe_0000_0000),
        f64::from_bits(0x3e4f_fffe_0000_0001),
        f64::from_bits(0x3e3f_fffd_ffff_ffff),
        f64::from_bits(0x3e3f_fffe_0000_0000),
        f64::from_bits(0x3f89_21f8_ffff_ffff),
        f64::from_bits(0x3f89_21f9_0000_0000),
        f64::from_bits(0x3f89_21fb_5444_2d18), // pi / 512
        f64::from_bits(0x3fe9_21fb_5444_2d18), // pi / 4
        f64::from_bits(0x3ff9_21fb_5444_2d18), // pi / 2
        f64::from_bits(0x4009_21fb_5444_2d18), // pi
        f64::from_bits(0x4019_21fb_5444_2d18), // 2*pi
        f64::from_bits(0x40b9_21f9_0000_0000), // CW2 boundary
        f64::from_bits(0x4169_21f9_0000_0000), // CW3 boundary
        f64::from_bits(0x4269_21f9_0000_0000), // DDRR boundary
        -f64::from_bits(0x4269_21f9_0000_0000),
        // Huge range-reduction stress (2^30 .. 2^1023) including Kahan worst cases
        f64::from_bits(0x43e0_0000_0000_0000),
        f64::from_bits(0x47e0_0000_0000_0000),
        f64::from_bits(0x52d4_683b_7599_2f11),
        f64::from_bits(0xd2d4_683b_7599_2f11),
        f64::from_bits(0x7fe0_0000_0000_0000),
        // Known hard-to-round trig points (sin/cos/tan accurate phases)
        f64::from_bits(0x3ff0_0000_0000_0000),
        f64::from_bits(0x4000_0000_0000_0000),
        f64::from_bits(0x427b_b66c_771d_c129),
        f64::from_bits(0x4712_3456_789a_bcde),
        f64::from_bits(0x4a59_e204_8a44_981c),
        f64::from_bits(0x3ff9_21fb_5444_2d18),
        f64::from_bits(0x3fb9_21fb_5444_2d18),
    ];
    for _ in 0..20_000_usize {
        trig_extra.push(rng.next_range(-1e4, 1e4));
    }
    check_unary(
        "sin_rz",
        crlibm::sin_rz,
        spyres_crlibm_sys::sin_rz,
        &trig_extra,
        0x4001,
    );
    check_unary(
        "cos_rz",
        crlibm::cos_rz,
        spyres_crlibm_sys::cos_rz,
        &trig_extra,
        0x4002,
    );
    check_unary(
        "tan_rz",
        crlibm::tan_rz,
        spyres_crlibm_sys::tan_rz,
        &trig_extra,
        0x4003,
    );
}

#[test]
fn test_crlibm_diff_trigpi_family() {
    let mut rng = SplitMix64(0x5000);
    let mut extra = vec![
        0.125,
        -0.125,
        0.375,
        -0.375,
        0.75,
        -0.75,
        1.25,
        -1.25,
        1.5,
        -1.5,
        2.5,
        -2.5,
        1.0 / 128.0,
        -1.0 / 128.0,
        f64::from_bits(0x3e00_0000_0000_0000),
        f64::from_bits(0xbe00_0000_0000_0000),
        f64::from_bits(0x3e00_0000_0000_0001),
        f64::from_bits(0x3e1f_ffff_ffff_ffff),
        f64::from_bits(0x3e20_0000_0000_0000),
        f64::from_bits(0x016f_ffff_ffff_ffff), // sub-2^-1000 SCS threshold
        f64::from_bits(0x0170_0000_0000_0000),
        f64::from_bits(0x816f_ffff_ffff_ffff),
        f64::from_bits(0x4290_0000_0000_0000), // 2^42
        f64::from_bits(0x4290_0000_0000_0001),
        f64::from_bits(0xc290_0000_0000_0001),
        f64::from_bits(0x432f_ffff_ffff_ffff), // 2^52 - ulp
        f64::from_bits(0x4330_0000_0000_0000), // 2^52
        f64::from_bits(0x4330_0000_0000_0001),
        f64::from_bits(0x4340_0000_0000_0000), // 2^53
        f64::from_bits(0xc340_0000_0000_0001),
    ];
    for k in -64..=64 {
        let base = f64::from(k) * 0.25;
        extra.push(base);
        extra.push(f64::from_bits(base.to_bits().wrapping_add(1)));
        extra.push(f64::from_bits(base.to_bits().wrapping_sub(1)));
    }
    for _ in 0..20_000_usize {
        extra.push(rng.next_range(-16.0, 16.0));
    }
    check_unary(
        "sinpi_rz",
        crlibm::sinpi_rz,
        spyres_crlibm_sys::sinpi_rz,
        &extra,
        0x5001,
    );
    check_unary(
        "cospi_rz",
        crlibm::cospi_rz,
        spyres_crlibm_sys::cospi_rz,
        &extra,
        0x5002,
    );
    check_unary(
        "tanpi_rz",
        crlibm::tanpi_rz,
        spyres_crlibm_sys::tanpi_rz,
        &extra,
        0x5003,
    );
}

#[test]
fn test_crlibm_diff_asincos_family() {
    let mut rng = SplitMix64(0x6000);
    let mut extra = vec![
        f64::from_bits(0x3e2f_ffff_ffff_ffff), // ASINSIMPLEBOUND - 1
        f64::from_bits(0x3e30_0000_0000_0000),
        f64::from_bits(0x3e3f_ffff_ffff_ffff), // ACOSSIMPLEBOUND - 1
        f64::from_bits(0x3e40_0000_0000_0000),
        f64::from_bits(0x3c2f_ffff_ffff_ffff), // ASINPISIMPLEBOUND - 1
        f64::from_bits(0x3c30_0000_0000_0000),
        f64::from_bits(0x3c8f_ffff_ffff_ffff), // ACOSPISIMPLEBOUND - 1
        f64::from_bits(0x3c90_0000_0000_0000),
        f64::from_bits(0x3f02_0000_0000_0000), // EXTRABOUND2
        f64::from_bits(0x3f50_0000_0000_0000), // EXTRABOUND
        f64::from_bits(0x3fde_9950_730c_4696), // ASINBADCASEX
        f64::from_bits(0xbfde_9950_730c_4696),
        f64::from_bits(0x3fef_ffff_ffff_ffff), // 1 - ulp
        f64::from_bits(0xbfef_ffff_ffff_ffff), // -1 + ulp
        f64::from_bits(0x3ff0_0000_0000_0001), // 1 + ulp
        f64::from_bits(0xbff0_0000_0000_0001), // -1 - ulp
        0.26,
        -0.26,
        0.5,
        -0.5,
        0.85,
        -0.85,
        0.9,
        -0.9,
        0.999_999,
        -0.999_999,
    ];
    for _ in 0..30_000_usize {
        extra.push(rng.next_range(-1.05, 1.05));
    }
    check_unary(
        "asin_rz",
        crlibm::asin_rz,
        spyres_crlibm_sys::asin_rz,
        &extra,
        0x6001,
    );
    check_unary(
        "acos_rd",
        crlibm::acos_rd,
        spyres_crlibm_sys::acos_rd,
        &extra,
        0x6002,
    );
    check_unary(
        "asinpi_rz",
        crlibm::asinpi_rz,
        spyres_crlibm_sys::asinpi_rz,
        &extra,
        0x6003,
    );
    check_unary(
        "acospi_rd",
        crlibm::acospi_rd,
        spyres_crlibm_sys::acospi_rd,
        &extra,
        0x6004,
    );
}

#[test]
fn test_crlibm_diff_atan_family() {
    let mut rng = SplitMix64(0x7000);
    let mut extra = vec![
        f64::from_bits(0x3e3f_ffff_ffff_ffff), // < 2^-27
        f64::from_bits(0x3e40_0000_0000_0000), // == 2^-27
        f64::from_bits(0xbe40_0000_0000_0000),
        f64::from_bits(0x434f_ffff_ffff_ffff), // < 2^54
        f64::from_bits(0x4350_0000_0000_0000), // == 2^54
        f64::from_bits(0xc350_0000_0000_0000),
        0.04,
        -0.04,
        0.047,
        -0.047,
        1.0,
        -1.0,
        64.0,
        -64.0,
        200.0,
        -200.0,
    ];
    for _ in 0..25_000_usize {
        extra.push(rng.next_range(-100.0, 100.0));
    }
    check_unary(
        "atan_rn",
        crlibm::atan_rn,
        spyres_crlibm_sys::atan_rn,
        &extra,
        0x7001,
    );
    check_unary(
        "atan_rz",
        crlibm::atan_rz,
        spyres_crlibm_sys::atan_rz,
        &extra,
        0x7002,
    );
    check_unary(
        "atanpi_rz",
        crlibm::atanpi_rz,
        spyres_crlibm_sys::atanpi_rz,
        &extra,
        0x7003,
    );
}

#[test]
fn test_crlibm_diff_csh_family() {
    let mut rng = SplitMix64(0x8000);
    let mut extra = vec![
        f64::from_bits(0x3e4f_ffff_ffff_ffff), // < 2^-26
        f64::from_bits(0x3e50_0000_0000_0000), // == 2^-26
        f64::from_bits(0xbe50_0000_0000_0000),
        // |x| around k = +-35 threshold and max_input_csh
        24.0,
        -24.0,
        25.0,
        -25.0,
        39.9,
        -39.9,
        40.1,
        -40.1,
        f64::from_bits(0x4086_33ce_8fb9_f87d), // near MAX_INPUT_CSH
        f64::from_bits(0x4086_33ce_8fb9_f87e),
        f64::from_bits(0xc086_33ce_8fb9_f87e),
        f64::from_bits(0x4086_33ce_8fb9_f87f),
        f64::from_bits(0xc086_33ce_8fb9_f87f),
        // Known accurate-phase / cancellation neighborhoods
        f64::from_bits(0x3fe6_2e42_fefa_39ef),
        -f64::from_bits(0x3fe6_2e42_fefa_39ef),
        710.0,
        -710.0,
    ];
    for _ in 0..25_000_usize {
        extra.push(rng.next_range(-712.0, 712.0));
    }
    check_unary(
        "cosh_rz",
        crlibm::cosh_rz,
        spyres_crlibm_sys::cosh_rz,
        &extra,
        0x8001,
    );
    check_unary(
        "sinh_rz",
        crlibm::sinh_rz,
        spyres_crlibm_sys::sinh_rz,
        &extra,
        0x8002,
    );
}

type DiffTmdCase = (&'static str, fn(f64) -> f64, fn(f64) -> f64, u64, u64);

const DIFF_TMD_CASES: [DiffTmdCase; 24] = [
    (
        "exp_rn",
        crlibm::exp_rn,
        spyres_crlibm_sys::exp_rn,
        0xc020_7881_db16_7480,
        0x3f31_5fce_c861_f924,
    ),
    (
        "exp_rd",
        crlibm::exp_rd,
        spyres_crlibm_sys::exp_rd,
        0xc014_16a2_b32c_276a,
        0x3f7a_fec9_162d_f893,
    ),
    (
        "expm1_rz",
        crlibm::expm1_rz,
        spyres_crlibm_sys::expm1_rz,
        0xc011_3a6a_2c3b_08d8,
        0xbfef_91a0_7366_7bbf,
    ),
    (
        "log_rn",
        crlibm::log_rn,
        spyres_crlibm_sys::log_rn,
        0x4023_881d_3a6e_cdbc,
        0x4002_3b2b_6a28_c11a,
    ),
    (
        "log_rz",
        crlibm::log_rz,
        spyres_crlibm_sys::log_rz,
        0x4022_4629_518f_b5f4,
        0x4001_b2dd_1fd1_091e,
    ),
    (
        "log2_rz",
        crlibm::log2_rz,
        spyres_crlibm_sys::log2_rz,
        0x4009_2a7a_3dca_4d3e,
        0x3ffa_7453_6e95_0b9b,
    ),
    (
        "log10_rn",
        crlibm::log10_rn,
        spyres_crlibm_sys::log10_rn,
        0x401e_e3f2_c92d_c734,
        0x3fec_688f_c61d_292f,
    ),
    (
        "log10_rz",
        crlibm::log10_rz,
        spyres_crlibm_sys::log10_rz,
        0x4023_2f8f_7fef_21d0,
        0x3fef_6c21_71a8_9f28,
    ),
    (
        "log1p_rz",
        crlibm::log1p_rz,
        spyres_crlibm_sys::log1p_rz,
        0x4007_f767_8417_3dee,
        0x3ff6_29f6_2d26_396e,
    ),
    (
        "sin_rz",
        crlibm::sin_rz,
        spyres_crlibm_sys::sin_rz,
        0xc012_f2c5_5beb_69f0,
        0x3fef_fd80_b877_d07d,
    ),
    (
        "cos_rz",
        crlibm::cos_rz,
        spyres_crlibm_sys::cos_rz,
        0xc023_f1be_15f7_5c0f,
        0xbfeb_5318_4ef1_6877,
    ),
    (
        "tan_rz",
        crlibm::tan_rz,
        spyres_crlibm_sys::tan_rz,
        0xc021_be11_a583_efbf,
        0x3fe3_c6a7_65d5_3183,
    ),
    (
        "sinpi_rz",
        crlibm::sinpi_rz,
        spyres_crlibm_sys::sinpi_rz,
        0xbfc4_5066_82c8_1e40,
        0xbfde_9a83_88a2_5e18,
    ),
    (
        "cospi_rz",
        crlibm::cospi_rz,
        spyres_crlibm_sys::cospi_rz,
        0xbffe_7898_d225_d1a0,
        0x3fee_91a0_5db8_3a98,
    ),
    (
        "tanpi_rz",
        crlibm::tanpi_rz,
        spyres_crlibm_sys::tanpi_rz,
        0x4006_a171_c9af_39dc,
        0xbfe3_1574_9a7a_6ba2,
    ),
    (
        "asin_rz",
        crlibm::asin_rz,
        spyres_crlibm_sys::asin_rz,
        0xbfc4_4c04_52cc_b91c,
        0xbfc4_620a_c9fc_c425,
    ),
    (
        "acos_rd",
        crlibm::acos_rd,
        spyres_crlibm_sys::acos_rd,
        0x3fe5_7bb4_dc0c_6174,
        0x3fea_b667_dc9d_5a15,
    ),
    (
        "asinpi_rz",
        crlibm::asinpi_rz,
        spyres_crlibm_sys::asinpi_rz,
        0x3fd1_f01f_00d7_5a3c,
        0x3fb7_2643_355b_ce24,
    ),
    (
        "acospi_rd",
        crlibm::acospi_rd,
        spyres_crlibm_sys::acospi_rd,
        0xbfee_e6da_6c62_71a7,
        0x3fed_52dd_40c3_bbd5,
    ),
    (
        "atan_rn",
        crlibm::atan_rn,
        spyres_crlibm_sys::atan_rn,
        0x4026_9317_78f9_49da,
        0x3ff7_b80a_68c0_0856,
    ),
    (
        "atan_rz",
        crlibm::atan_rz,
        spyres_crlibm_sys::atan_rz,
        0xbfa4_d977_bae7_d000,
        0xbfa4_d685_34dc_d17c,
    ),
    (
        "atanpi_rz",
        crlibm::atanpi_rz,
        spyres_crlibm_sys::atanpi_rz,
        0x3fc0_0c17_d230_0a80,
        0x3fa4_5370_37c0_7229,
    ),
    (
        "cosh_rz",
        crlibm::cosh_rz,
        spyres_crlibm_sys::cosh_rz,
        0x3f52_1b37_741a_6000,
        0x3ff0_0000_a3eb_59a0,
    ),
    (
        "sinh_rz",
        crlibm::sinh_rz,
        spyres_crlibm_sys::sinh_rz,
        0xc00b_39db_2951_6f64,
        0xc02e_0743_cc50_f728,
    ),
];

#[test]
fn test_crlibm_accurate_phase_tmd_vectors_match_c() {
    for (name, r_fn, c_fn, in_bits, out_bits) in DIFF_TMD_CASES {
        let x = f64::from_bits(in_bits);
        let r = r_fn(x).to_bits();
        let c = x86_nan(x.is_nan(), c_fn(x)).to_bits();
        assert_eq!(r, out_bits, "{name} TMD rust mismatch");
        assert_eq!(c, out_bits, "{name} TMD c mismatch");
    }
    let px = f64::from_bits(0x4012_84a0_65a5_835c);
    let py = f64::from_bits(0x400d_5ec6_e5b5_6d9c);
    assert_eq!(crlibm::pow_rn(px, py).to_bits(), 0x4071_590f_a47f_338e);
    assert_eq!(
        x86_nan(
            px.is_nan() || py.is_nan(),
            spyres_crlibm_sys::pow_rn(px, py)
        )
        .to_bits(),
        0x4071_590f_a47f_338e
    );
}

#[test]
fn test_crlibm_pure_rust_regression_snapshot_matches_bit_for_bit() {
    use std::fs;
    use std::path::Path;

    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/crlibm_pure_rust_regression_snapshot.tsv");
    let raw = fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    let mut seen_funcs = std::collections::BTreeSet::new();
    let mut row_count = 0_usize;

    for (line_idx, raw_line) in raw.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        assert_eq!(
            cols.len(),
            6,
            "expected 6 tab-separated columns at line {}",
            line_idx + 1
        );
        let func = cols[0];
        let xb = u64::from_str_radix(cols[3], 16).expect("valid hex x");
        let yb = u64::from_str_radix(cols[4], 16).expect("valid hex y");
        let expected = u64::from_str_radix(cols[5], 16).expect("valid hex out");
        let x = f64::from_bits(xb);
        let y = f64::from_bits(yb);
        let args_nan = x.is_nan() || (func == "pow_rn" && y.is_nan());

        let (rust_out, c_raw) = match func {
            "exp_rn" => (crlibm::exp_rn(x), spyres_crlibm_sys::exp_rn(x)),
            "exp_rd" => (crlibm::exp_rd(x), spyres_crlibm_sys::exp_rd(x)),
            "expm1_rz" => (crlibm::expm1_rz(x), spyres_crlibm_sys::expm1_rz(x)),
            "log_rn" => (crlibm::log_rn(x), spyres_crlibm_sys::log_rn(x)),
            "log_rz" => (crlibm::log_rz(x), spyres_crlibm_sys::log_rz(x)),
            "log2_rz" => (crlibm::log2_rz(x), spyres_crlibm_sys::log2_rz(x)),
            "log10_rn" => (crlibm::log10_rn(x), spyres_crlibm_sys::log10_rn(x)),
            "log10_rz" => (crlibm::log10_rz(x), spyres_crlibm_sys::log10_rz(x)),
            "log1p_rz" => (crlibm::log1p_rz(x), spyres_crlibm_sys::log1p_rz(x)),
            "sin_rz" => (crlibm::sin_rz(x), spyres_crlibm_sys::sin_rz(x)),
            "cos_rz" => (crlibm::cos_rz(x), spyres_crlibm_sys::cos_rz(x)),
            "tan_rz" => (crlibm::tan_rz(x), spyres_crlibm_sys::tan_rz(x)),
            "sinpi_rz" => (crlibm::sinpi_rz(x), spyres_crlibm_sys::sinpi_rz(x)),
            "cospi_rz" => (crlibm::cospi_rz(x), spyres_crlibm_sys::cospi_rz(x)),
            "tanpi_rz" => (crlibm::tanpi_rz(x), spyres_crlibm_sys::tanpi_rz(x)),
            "asin_rz" => (crlibm::asin_rz(x), spyres_crlibm_sys::asin_rz(x)),
            "acos_rd" => (crlibm::acos_rd(x), spyres_crlibm_sys::acos_rd(x)),
            "asinpi_rz" => {
                (crlibm::asinpi_rz(x), spyres_crlibm_sys::asinpi_rz(x))
            }
            "acospi_rd" => {
                (crlibm::acospi_rd(x), spyres_crlibm_sys::acospi_rd(x))
            }
            "atan_rn" => (crlibm::atan_rn(x), spyres_crlibm_sys::atan_rn(x)),
            "atan_rz" => (crlibm::atan_rz(x), spyres_crlibm_sys::atan_rz(x)),
            "atanpi_rz" => {
                (crlibm::atanpi_rz(x), spyres_crlibm_sys::atanpi_rz(x))
            }
            "cosh_rz" => (crlibm::cosh_rz(x), spyres_crlibm_sys::cosh_rz(x)),
            "sinh_rz" => (crlibm::sinh_rz(x), spyres_crlibm_sys::sinh_rz(x)),
            "pow_rn" => (crlibm::pow_rn(x, y), spyres_crlibm_sys::pow_rn(x, y)),
            other => panic!("unknown crlibm function `{other}` in TSV"),
        };
        let c_out = x86_nan(args_nan, c_raw);

        assert_eq!(
            rust_out.to_bits(),
            expected,
            "pure-Rust TSV mismatch at line {} ({func} x={xb:#018x} y={yb:#018x})",
            line_idx + 1
        );
        assert_eq!(
            c_out.to_bits(),
            expected,
            "C oracle TSV mismatch at line {} ({func} x={xb:#018x} y={yb:#018x})",
            line_idx + 1
        );
        seen_funcs.insert(func.to_string());
        row_count += 1;
    }

    assert_eq!(
        seen_funcs.len(),
        25,
        "must cover all 25 crlibm math functions"
    );
    assert!(
        row_count >= 250,
        "expected >= 250 regression snapshot rows, got {row_count}"
    );
}
