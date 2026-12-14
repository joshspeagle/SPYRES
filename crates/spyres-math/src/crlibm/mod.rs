// SPDX-License-Identifier: GPL-3.0-or-later
//! Pure-Rust INRIA `crlibm 1.0beta4` elementary math implementation
//! (`#![forbid(unsafe_code)]`, bit-for-bit identical across `x86_64` &
//! `aarch64`).

mod asincos;
mod atan;
mod csh;
mod dd;
mod exp;
mod log;
mod pow;
pub(crate) mod rem_pio2;
pub(crate) mod scs;
mod tables;
mod td;
mod trig;
mod trigpi;

use crate::sse_ops::X86_DEFAULT_NAN;

/// Returns the pure-Rust `crlibm` result `r`, or the `x86_64` default NaN when
/// `r` is a NaN created from non-NaN arguments (`args_nan == false`), so
/// `Strict` mode matches `x86_64` MESA `26.4.1` bit-for-bit on every
/// architecture including `aarch64` (`#165`).
#[inline]
fn x86_nan(args_nan: bool, r: f64) -> f64 {
    if r.is_nan() && !args_nan {
        f64::from_bits(X86_DEFAULT_NAN)
    } else {
        r
    }
}

macro_rules! crlibm_unary {
    ($submod:ident :: $name:ident) => {
        #[doc = concat!("Pure-Rust `crlibm::", stringify!($name), "` with the `x86_64` default-NaN rule.")]
        #[must_use]
        #[inline]
        pub fn $name(x: f64) -> f64 {
            x86_nan(x.is_nan(), $submod::$name(x))
        }
    };
}

crlibm_unary!(asincos::acos_rd);
crlibm_unary!(asincos::acospi_rd);
crlibm_unary!(asincos::asin_rz);
crlibm_unary!(asincos::asinpi_rz);
crlibm_unary!(atan::atan_rn);
crlibm_unary!(atan::atan_rz);
crlibm_unary!(atan::atanpi_rz);
crlibm_unary!(csh::cosh_rz);
crlibm_unary!(csh::sinh_rz);
crlibm_unary!(exp::exp_rd);
crlibm_unary!(exp::exp_rn);
crlibm_unary!(exp::expm1_rz);
crlibm_unary!(log::log10_rn);
crlibm_unary!(log::log10_rz);
crlibm_unary!(log::log1p_rz);
crlibm_unary!(log::log2_rz);
crlibm_unary!(log::log_rn);
crlibm_unary!(log::log_rz);
crlibm_unary!(trig::cos_rz);
crlibm_unary!(trig::sin_rz);
crlibm_unary!(trig::tan_rz);
crlibm_unary!(trigpi::cospi_rz);
crlibm_unary!(trigpi::sinpi_rz);
crlibm_unary!(trigpi::tanpi_rz);

/// Pure-Rust `crlibm::pow_rn` with the `x86_64` default-NaN rule.
#[must_use]
#[inline]
pub fn pow_rn(x: f64, y: f64) -> f64 {
    x86_nan(x.is_nan() || y.is_nan(), pow::pow_rn(x, y))
}

/// No-op initialization hook replacing `crlibm_init()` in strict IEEE-754
/// Rust; always returns `0`.
#[must_use]
pub fn crlibm_init() -> u64 {
    0
}

#[cfg(test)]
std::thread_local! {
    static ACCURATE_PHASE_HITS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

#[cfg(test)]
#[inline]
pub(crate) fn mark_accurate_phase() {
    ACCURATE_PHASE_HITS.with(|c| c.set(c.get() + 1));
}

#[cfg(test)]
fn reset_and_measure_accurate<F: FnOnce() -> f64>(f: F) -> (f64, usize) {
    ACCURATE_PHASE_HITS.with(|c| c.set(0));
    let out = f();
    let hits = ACCURATE_PHASE_HITS.with(std::cell::Cell::get);
    (out, hits)
}

#[cfg(test)]
mod foundation_tests {
    use super::dd::{add12, mul12};
    use super::rem_pio2::rem_pio2_scs;
    use super::scs::Scs;
    use super::td::{renormalize3, round_to_nearest3};

    #[test]
    fn foundation_dd_td_scs_rem_pio2_smoke() {
        let (s, e) = add12(1.0, 1e-17);
        assert_eq!(s, 1.0);
        assert_eq!(e, 1e-17);
        let (mh, ml) = mul12(1.0 + 2e-16, 1.0 + 3e-16);
        assert!((mh + ml - (1.0 + 5e-16)).abs() < 1e-30);
        let (rh, rm, rl) = renormalize3(1.0, 1e-16, 1e-32);
        assert_eq!(round_to_nearest3(rh, rm, rl), 1.0);

        let a = Scs::from_f64(3.25);
        let b = Scs::from_f64(1.5);
        assert_eq!(a.add(b).to_f64_rn(), 4.75);
        assert_eq!(a.sub(b).to_f64_rn(), 1.75);
        assert_eq!(a.mul(b).to_f64_rn(), 4.875);
        assert_eq!(a.div(b).to_f64_rn(), 3.25 / 1.5);

        let big = Scs::from_f64(1e100);
        let (_n, rem) = rem_pio2_scs(&big);
        assert!(rem.to_f64_rn().abs() <= 0.79);

        let huge = Scs::from_f64(f64::MAX);
        let (_n2, rem2) = rem_pio2_scs(&huge);
        assert!(rem2.to_f64_rn().abs() <= 0.79);
    }

    type UnaryTmdCase = (&'static str, fn(f64) -> f64, u64, u64);

    const UNARY_TMD_CASES: [UnaryTmdCase; 24] = [
        (
            "exp_rn",
            super::exp_rn,
            0xc020_7881_db16_7480,
            0x3f31_5fce_c861_f924,
        ),
        (
            "exp_rd",
            super::exp_rd,
            0xc014_16a2_b32c_276a,
            0x3f7a_fec9_162d_f893,
        ),
        (
            "expm1_rz",
            super::expm1_rz,
            0xc011_3a6a_2c3b_08d8,
            0xbfef_91a0_7366_7bbf,
        ),
        (
            "log_rn",
            super::log_rn,
            0x4023_881d_3a6e_cdbc,
            0x4002_3b2b_6a28_c11a,
        ),
        (
            "log_rz",
            super::log_rz,
            0x4022_4629_518f_b5f4,
            0x4001_b2dd_1fd1_091e,
        ),
        (
            "log2_rz",
            super::log2_rz,
            0x4009_2a7a_3dca_4d3e,
            0x3ffa_7453_6e95_0b9b,
        ),
        (
            "log10_rn",
            super::log10_rn,
            0x401e_e3f2_c92d_c734,
            0x3fec_688f_c61d_292f,
        ),
        (
            "log10_rz",
            super::log10_rz,
            0x4023_2f8f_7fef_21d0,
            0x3fef_6c21_71a8_9f28,
        ),
        (
            "log1p_rz",
            super::log1p_rz,
            0x4007_f767_8417_3dee,
            0x3ff6_29f6_2d26_396e,
        ),
        (
            "sin_rz",
            super::sin_rz,
            0xc012_f2c5_5beb_69f0,
            0x3fef_fd80_b877_d07d,
        ),
        (
            "cos_rz",
            super::cos_rz,
            0xc023_f1be_15f7_5c0f,
            0xbfeb_5318_4ef1_6877,
        ),
        (
            "tan_rz",
            super::tan_rz,
            0xc021_be11_a583_efbf,
            0x3fe3_c6a7_65d5_3183,
        ),
        (
            "sinpi_rz",
            super::sinpi_rz,
            0xbfc4_5066_82c8_1e40,
            0xbfde_9a83_88a2_5e18,
        ),
        (
            "cospi_rz",
            super::cospi_rz,
            0xbffe_7898_d225_d1a0,
            0x3fee_91a0_5db8_3a98,
        ),
        (
            "tanpi_rz",
            super::tanpi_rz,
            0x4006_a171_c9af_39dc,
            0xbfe3_1574_9a7a_6ba2,
        ),
        (
            "asin_rz",
            super::asin_rz,
            0xbfc4_4c04_52cc_b91c,
            0xbfc4_620a_c9fc_c425,
        ),
        (
            "acos_rd",
            super::acos_rd,
            0x3fe5_7bb4_dc0c_6174,
            0x3fea_b667_dc9d_5a15,
        ),
        (
            "asinpi_rz",
            super::asinpi_rz,
            0x3fd1_f01f_00d7_5a3c,
            0x3fb7_2643_355b_ce24,
        ),
        (
            "acospi_rd",
            super::acospi_rd,
            0xbfee_e6da_6c62_71a7,
            0x3fed_52dd_40c3_bbd5,
        ),
        (
            "atan_rn",
            super::atan_rn,
            0x4026_9317_78f9_49da,
            0x3ff7_b80a_68c0_0856,
        ),
        (
            "atan_rz",
            super::atan_rz,
            0xbfa4_d977_bae7_d000,
            0xbfa4_d685_34dc_d17c,
        ),
        (
            "atanpi_rz",
            super::atanpi_rz,
            0x3fc0_0c17_d230_0a80,
            0x3fa4_5370_37c0_7229,
        ),
        (
            "cosh_rz",
            super::cosh_rz,
            0x3f52_1b37_741a_6000,
            0x3ff0_0000_a3eb_59a0,
        ),
        (
            "sinh_rz",
            super::sinh_rz,
            0xc00b_39db_2951_6f64,
            0xc02e_0743_cc50_f728,
        ),
    ];

    #[test]
    fn accurate_phase_triggers_across_all_25_functions() {
        for (name, f, in_bits, out_bits) in UNARY_TMD_CASES {
            let (out, hits) = super::reset_and_measure_accurate(|| {
                f(f64::from_bits(in_bits))
            });
            assert!(hits >= 1, "{name} did not trigger accurate phase");
            assert_eq!(
                out.to_bits(),
                out_bits,
                "{name} accurate output mismatch"
            );
        }

        let (pow_out, pow_hits) = super::reset_and_measure_accurate(|| {
            super::pow_rn(
                f64::from_bits(0x4012_84a0_65a5_835c),
                f64::from_bits(0x400d_5ec6_e5b5_6d9c),
            )
        });
        assert!(pow_hits >= 1, "pow_rn did not trigger accurate phase");
        assert_eq!(pow_out.to_bits(), 0x4071_590f_a47f_338e);
    }
}
