// SPDX-License-Identifier: GPL-3.0-or-later
//! The libquadmath and libgfortran `real(16)` routines that GYRE's
//! `tidal_coeff_m` calls (`cosq`, `sinq`, `atan2q`, `sqrtq`), transcribed
//! from GCC 15.2.0, the GCC of MESA SDK `x86_64-linux-26.6.1` (sources and
//! SHA-256 in `tests/data/gcc_15_2_0/SOURCES.tsv`).
//!
//! The reference `tidal_coeff_m.o` calls `cosq`, `sinq`, `atan2q` and
//! `sqrtq` from the SDK's `libquadmath.a`, `_gfortran_pow_r16_i4` from
//! `libgfortran.a` ([`Quad::powi_f90`]) and libgcc's soft-fp `__addtf3`,
//! `__subtf3`, `__multf3`, `__divtf3`, `__extenddftf2`, `__trunctfdf2`,
//! `__floatsitf` and `__lttf2` ([`Quad`]). The SDK objects of these routines
//! call only soft-fp arithmetic, `fabsq`, `signbitq`, `__fixtfsi` and, in the
//! argument reduction, the binary64 `floor` and `scalbn`; the constant tables
//! (`quadmath_data.rs`) are generated from the cited sources and agree with
//! the `.rodata` of the SDK objects (up to sign where GCC folded a negation
//! into an addition, which gives the same values).
//!
//! `sqrtq` takes its soft-fp branch (`FP_SQRT_Q`, the SDK `sqrtq.o` calls no
//! `sqrt`, `sqrtl` or `frexpq`), which rounds the exact square root to
//! nearest, ties to even; [`sqrtq`] computes the same correctly rounded value
//! with integer arithmetic.

// The transcription keeps C's integer conversions: word extraction from the
// binary128 bits, the `int32_t` arithmetic of the reduction, its array
// indices, and `(int32_t)` truncation of binary64 values that upstream keeps
// in range. `(x - x) / (x - x)` is upstream's NaN with the invalid flag.
#![allow(
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::eq_op,
    clippy::explicit_counter_loop
)]

use crate::quadmath_data::{
    ATAN2Q_C, ATAN2Q_HALF, ATANTBL, ATAN_EIGHTH, ATAN_HUGE, ATAN_PQ,
    COSQ_KERNEL_C, PIO2, REM_PIO2Q_C, SINCOSQ_TABLE, SINQ_KERNEL_C,
    TWO_OVER_PI,
};
use spyres_math::Quad;

/// Sign bit of the high 64-bit word.
const SIGN64: u64 = 0x8000_0000_0000_0000;

/// The high 64-bit word as a signed integer (`GET_FLT128_MSW64`,
/// `libquadmath/quadmath-imp.h:186-191`).
fn msw(x: Quad) -> i64 {
    ((x.to_bits() >> 64) as u64) as i64
}

/// The low 64-bit word (`GET_FLT128_WORDS64`, `libquadmath/quadmath-imp.h:168-173`).
fn lsw(x: Quad) -> u64 {
    x.to_bits() as u64
}

/// `SET_FLT128_WORDS64` (`libquadmath/quadmath-imp.h:177-182`).
fn from_words(hi: u64, lo: u64) -> Quad {
    Quad::from_bits((u128::from(hi) << 64) | u128::from(lo))
}

fn q(bits: u128) -> Quad {
    Quad::from_bits(bits)
}

/// libgcc soft-fp `__fixtfsi`: truncation toward zero to `int`; an
/// out-of-range value or a NaN gives `INT_MAX` or `INT_MIN` by its sign bit
/// (`_FP_TO_INT` with `rsigned = 1`).
#[must_use]
pub fn fixtfsi(x: Quad) -> i32 {
    let bits = x.to_bits();
    let neg = (bits >> 127) != 0;
    let biased = ((bits >> 112) & 0x7fff) as i32;
    if biased < 16383 {
        return 0;
    }
    let e = biased - 16383;
    if e >= 31 {
        // Only -2^31 itself fits among values with e == 31.
        let frac = bits & ((1_u128 << 112) - 1);
        if neg && e == 31 && frac == 0 {
            return i32::MIN;
        }
        return if neg { i32::MIN } else { i32::MAX };
    }
    let sig = (bits & ((1_u128 << 112) - 1)) | (1_u128 << 112);
    let mag = (sig >> (112 - e)) as i64;
    let v = if neg { -mag } else { mag };
    v as i32
}

/// `sqrtq` (`libquadmath/math/sqrtq.c:19-89`, soft-fp branch at lines 37-47): the square
/// root rounded to nearest, ties to even.
#[must_use]
pub fn sqrtq(x: Quad) -> Quad {
    // `if (isnanq (x) || (isinfq (x) && x > 0)) return x;` (:25-26)
    if x.is_nan() || (x.is_infinite() && !x.is_sign_negative()) {
        return x;
    }
    // `if (x == 0) return x;` (:28-29)
    if x == Quad::ZERO {
        return x;
    }
    // `return (x - x) / (x - x);` for x < 0 (:31-35)
    if x < Quad::ZERO {
        return (x - x) / (x - x);
    }
    let bits = x.to_bits();
    let biased = ((bits >> 112) & 0x7fff) as i32;
    let frac = bits & ((1_u128 << 112) - 1);
    // Value = m * 2^(e - 112) with m in [2^112, 2^113).
    let (mut m, mut e) = if biased == 0 {
        let shift = frac.leading_zeros() - 15;
        (frac << shift, 1 - 16383 - shift as i32)
    } else {
        (frac | (1_u128 << 112), biased - 16383)
    };
    if e & 1 != 0 {
        m <<= 1;
        e -= 1;
    }
    // sqrt(m * 2^116) in [2^114, 2^115): 115 root bits, digit by digit on
    // the radicand R = m << 116 (230 bits, fed two bits at a time).
    let mut root: u128 = 0;
    let mut rem: u128 = 0;
    for i in (0..115).rev() {
        let pos = 2 * i;
        let pair = if pos >= 116 {
            (m >> (pos - 116)) & 3
        } else {
            0
        };
        rem = (rem << 2) | pair;
        let trial = (root << 2) | 1;
        if rem >= trial {
            rem -= trial;
            root = (root << 1) | 1;
        } else {
            root <<= 1;
        }
    }
    // Round the 115-bit root to 113 bits; the remainder is the sticky bit.
    let low = root & 3;
    let mut sig = root >> 2;
    let sticky = rem != 0;
    let round_up = low > 2 || (low == 2 && (sticky || sig & 1 == 1));
    // low == 2 with no sticky cannot occur (no exact half-way square root),
    // but the tie rule is kept for completeness.
    if round_up {
        sig += 1;
    }
    let mut exp = e / 2;
    if sig == (1_u128 << 113) {
        sig >>= 1;
        exp += 1;
    }
    let biased_out = (exp + 16383) as u128;
    Quad::from_bits((biased_out << 112) | (sig & ((1_u128 << 112) - 1)))
}

// Indices into the kernel `c[]` arrays (`libquadmath/math/cosq_kernel.c:22-70`,
// `libquadmath/math/sinq_kernel.c:22-70`).
const ONE: usize = 0;
const SCOS: usize = 1;
const POLY: usize = 6;
const SSIN: usize = 14;

/// `__quadmath_kernel_cosq` (`libquadmath/math/cosq_kernel.c:78-130`).
fn kernel_cosq(mut x: Quad, mut y: Quad) -> Quad {
    let c = |i: usize| q(COSQ_KERNEL_C[i]);
    let ix = msw(x);
    let tix = ((ix as u64) >> 32) as u32 & !0x8000_0000_u32;
    if tix < 0x3ffc_3000 {
        if tix < 0x3fc6_0000 && fixtfsi(x) == 0 {
            return c(ONE);
        }
        let z = x * x;
        return c(ONE)
            + (z * (c(POLY)
                + z * (c(POLY + 1)
                    + z * (c(POLY + 2)
                        + z * (c(POLY + 3)
                            + z * (c(POLY + 4)
                                + z * (c(POLY + 5)
                                    + z * (c(POLY + 6)
                                        + z * c(POLY + 7)))))))));
    }
    let index0 = 0x3ffe_u32.wrapping_sub(tix >> 16);
    let hix =
        tix.wrapping_add(0x200_u32 << index0) & (0xffff_fc00_u32 << index0);
    if x.is_sign_negative() {
        x = -x;
        y = -y;
    }
    let index = match index0 {
        0 => ((45_u32 << 10).wrapping_add(hix).wrapping_sub(0x3ffe_0000)) >> 8,
        1 => ((13_u32 << 11).wrapping_add(hix).wrapping_sub(0x3ffd_0000)) >> 9,
        _ => (hix.wrapping_sub(0x3ffc_3000)) >> 10,
    } as usize;
    let h = from_words(u64::from(hix) << 32, 0);
    let l = y - (h - x);
    let z = l * l;
    let sin_l = l
        * (c(ONE)
            + z * (c(SSIN)
                + z * (c(SSIN + 1)
                    + z * (c(SSIN + 2)
                        + z * (c(SSIN + 3) + z * c(SSIN + 4))))));
    let cos_l_m1 = z
        * (c(SCOS)
            + z * (c(SCOS + 1)
                + z * (c(SCOS + 2) + z * (c(SCOS + 3) + z * c(SCOS + 4)))));
    let t = |k: usize| q(SINCOSQ_TABLE[index + k]);
    t(0) + (t(1) - (t(2) * sin_l - t(0) * cos_l_m1))
}

/// `__quadmath_kernel_sinq` (`libquadmath/math/sinq_kernel.c:78-133`).
fn kernel_sinq(mut x: Quad, y: Quad, iy: bool) -> Quad {
    let c = |i: usize| q(SINQ_KERNEL_C[i]);
    let ix = msw(x);
    let tix = ((ix as u64) >> 32) as u32 & !0x8000_0000_u32;
    if tix < 0x3ffc_3000 {
        // `math_check_force_underflow (x)` only raises a flag.
        if tix < 0x3fc6_0000 && fixtfsi(x) == 0 {
            return x;
        }
        let z = x * x;
        return x
            + (x * (z
                * (c(POLY)
                    + z * (c(POLY + 1)
                        + z * (c(POLY + 2)
                            + z * (c(POLY + 3)
                                + z * (c(POLY + 4)
                                    + z * (c(POLY + 5)
                                        + z * (c(POLY + 6)
                                            + z * c(POLY + 7))))))))));
    }
    let index0 = 0x3ffe_u32.wrapping_sub(tix >> 16);
    let hix =
        tix.wrapping_add(0x200_u32 << index0) & (0xffff_fc00_u32 << index0);
    x = x.abs();
    let index = match index0 {
        0 => ((45_u32 << 10).wrapping_add(hix).wrapping_sub(0x3ffe_0000)) >> 8,
        1 => ((13_u32 << 11).wrapping_add(hix).wrapping_sub(0x3ffd_0000)) >> 9,
        _ => (hix.wrapping_sub(0x3ffc_3000)) >> 10,
    } as usize;
    let h = from_words(u64::from(hix) << 32, 0);
    let l = if iy {
        (if ix < 0 { -y } else { y }) - (h - x)
    } else {
        x - h
    };
    let z = l * l;
    let sin_l = l
        * (c(ONE)
            + z * (c(SSIN)
                + z * (c(SSIN + 1)
                    + z * (c(SSIN + 2)
                        + z * (c(SSIN + 3) + z * c(SSIN + 4))))));
    let cos_l_m1 = z
        * (c(SCOS)
            + z * (c(SCOS + 1)
                + z * (c(SCOS + 2) + z * (c(SCOS + 3) + z * c(SCOS + 4)))));
    let t = |k: usize| q(SINCOSQ_TABLE[index + k]);
    // SINCOSL_COS_HI 0, COS_LO 1, SIN_HI 2, SIN_LO 3 (:72-75)
    let z = t(2) + ((t(3) + (t(2) * cos_l_m1)) + (t(0) * sin_l));
    if ix < 0 {
        -z
    } else {
        z
    }
}

/// `scalbn(x, n)` for the binary64 values of the argument reduction: an exact
/// power-of-two scaling (glibc `scalbn`), done here by multiplying by exact
/// powers of two; results stay in the normal range for the inputs of
/// [`kernel_rem_pio2`].
fn scalbn(x: f64, n: i32) -> f64 {
    let mut x = x;
    let mut n = n;
    while n > 1023 {
        x *= f64::from_bits(0x7fe0_0000_0000_0000); // 2^1023
        n -= 1023;
    }
    while n < -1022 {
        x *= f64::from_bits(0x0010_0000_0000_0000); // 2^-1022
        n += 1022;
    }
    x * f64::from_bits(((n + 1023) as u64) << 52)
}

/// `__quadmath_kernel_rem_pio2` (`libquadmath/math/rem_pio2q.c:153-308`):
/// the fdlibm multi-precision reduction in binary64; returns `n & 7` and
/// writes `y[0..]` (three terms for `prec = 3`).
#[allow(clippy::too_many_lines)]
fn kernel_rem_pio2(
    x: &[f64; 5],
    y: &mut [f64; 3],
    e0: i32,
    nx: i32,
    prec: usize,
) -> i32 {
    const INIT_JK: [i32; 4] = [2, 3, 4, 6];
    const TWO24: f64 = 16_777_216.0;
    const TWON24: f64 = f64::from_bits(0x3e70_0000_0000_0000); // 2^-24
    let pio2 = |k: usize| f64::from_bits(PIO2[k]);
    let ipio2 = |k: i32| TWO_OVER_PI[k as usize];
    let mut iq = [0_i32; 20];
    let mut f = [0.0_f64; 20];
    let mut fq = [0.0_f64; 20];
    let mut q = [0.0_f64; 20];

    let jk = INIT_JK[prec];
    let jp = jk;
    let jx = nx - 1;
    let mut jv = (e0 - 3) / 24;
    if jv < 0 {
        jv = 0;
    }
    let mut q0 = e0 - 24 * (jv + 1);

    let mut j = jv - jx;
    let m = jx + jk;
    for i in 0..=m {
        f[i as usize] = if j < 0 { 0.0 } else { f64::from(ipio2(j)) };
        j += 1;
    }
    for i in 0..=jk {
        let mut fw = 0.0;
        for j in 0..=jx {
            fw += x[j as usize] * f[(jx + i - j) as usize];
        }
        q[i as usize] = fw;
    }

    let mut jz = jk;
    let mut z;
    let mut n;
    let mut ih;
    loop {
        // recompute:
        let mut i = 0_i32;
        let mut jj = jz;
        z = q[jz as usize];
        while jj > 0 {
            let fw = f64::from((TWON24 * z) as i32);
            iq[i as usize] = (z - TWO24 * fw) as i32;
            z = q[(jj - 1) as usize] + fw;
            i += 1;
            jj -= 1;
        }

        z = scalbn(z, q0);
        z -= 8.0 * (z * 0.125).floor();
        n = z as i32;
        z -= f64::from(n);
        ih = 0;
        if q0 > 0 {
            let i = iq[(jz - 1) as usize] >> (24 - q0);
            n += i;
            iq[(jz - 1) as usize] -= i << (24 - q0);
            ih = iq[(jz - 1) as usize] >> (23 - q0);
        } else if q0 == 0 {
            ih = iq[(jz - 1) as usize] >> 23;
        } else if z >= 0.5 {
            ih = 2;
        }

        if ih > 0 {
            n += 1;
            let mut carry = 0;
            for i in 0..jz {
                let j = iq[i as usize];
                if carry == 0 {
                    if j != 0 {
                        carry = 1;
                        iq[i as usize] = 0x0100_0000 - j;
                    }
                } else {
                    iq[i as usize] = 0x00ff_ffff - j;
                }
            }
            if q0 > 0 {
                match q0 {
                    1 => iq[(jz - 1) as usize] &= 0x007f_ffff,
                    2 => iq[(jz - 1) as usize] &= 0x003f_ffff,
                    _ => {}
                }
            }
            if ih == 2 {
                z = 1.0 - z;
                if carry != 0 {
                    z -= scalbn(1.0, q0);
                }
            }
        }

        if z == 0.0 {
            let mut j = 0;
            let mut i = jz - 1;
            while i >= jk {
                j |= iq[i as usize];
                i -= 1;
            }
            if j == 0 {
                let mut k = 1;
                while iq[(jk - k) as usize] == 0 {
                    k += 1;
                }
                for i in (jz + 1)..=(jz + k) {
                    f[(jx + i) as usize] = f64::from(ipio2(jv + i));
                    let mut fw = 0.0;
                    for j in 0..=jx {
                        fw += x[j as usize] * f[(jx + i - j) as usize];
                    }
                    q[i as usize] = fw;
                }
                jz += k;
                continue;
            }
        }
        break;
    }

    if z == 0.0 {
        jz -= 1;
        q0 -= 24;
        while iq[jz as usize] == 0 {
            jz -= 1;
            q0 -= 24;
        }
    } else {
        z = scalbn(z, -q0);
        if z >= TWO24 {
            let fw = f64::from((TWON24 * z) as i32);
            iq[jz as usize] = (z - TWO24 * fw) as i32;
            jz += 1;
            q0 += 24;
            iq[jz as usize] = fw as i32;
        } else {
            iq[jz as usize] = z as i32;
        }
    }

    let mut fw = scalbn(1.0, q0);
    let mut i = jz;
    while i >= 0 {
        q[i as usize] = fw * f64::from(iq[i as usize]);
        fw *= TWON24;
        i -= 1;
    }

    let mut i = jz;
    while i >= 0 {
        let mut fw = 0.0;
        let mut k = 0;
        while k <= jp && k <= jz - i {
            fw += pio2(k as usize) * q[(i + k) as usize];
            k += 1;
        }
        fq[(jz - i) as usize] = fw;
        i -= 1;
    }

    match prec {
        0 => {
            let mut fw = 0.0;
            let mut i = jz;
            while i >= 0 {
                fw += fq[i as usize];
                i -= 1;
            }
            y[0] = if ih == 0 { fw } else { -fw };
        }
        1 | 2 => {
            let mut fw = 0.0;
            let mut i = jz;
            while i >= 0 {
                fw += fq[i as usize];
                i -= 1;
            }
            y[0] = if ih == 0 { fw } else { -fw };
            fw = fq[0] - fw;
            for i in 1..=jz {
                fw += fq[i as usize];
            }
            y[1] = if ih == 0 { fw } else { -fw };
        }
        _ => {
            let mut i = jz;
            while i > 0 {
                let fv = fq[(i - 1) as usize] + fq[i as usize];
                fq[i as usize] += fq[(i - 1) as usize] - fv;
                fq[(i - 1) as usize] = fv;
                i -= 1;
            }
            let mut i = jz;
            while i > 1 {
                let fv = fq[(i - 1) as usize] + fq[i as usize];
                fq[i as usize] += fq[(i - 1) as usize] - fv;
                fq[(i - 1) as usize] = fv;
                i -= 1;
            }
            let mut fw = 0.0;
            let mut i = jz;
            while i >= 2 {
                fw += fq[i as usize];
                i -= 1;
            }
            if ih == 0 {
                y[0] = fq[0];
                y[1] = fq[1];
                y[2] = fw;
            } else {
                y[0] = -fq[0];
                y[1] = -fq[1];
                y[2] = -fw;
            }
        }
    }
    n & 7
}

/// `__quadmath_rem_pio2q` (`libquadmath/math/rem_pio2q.c:508-587`): `x`
/// reduced by a multiple `n` of `pi/2` into `y[0] + y[1]`; returns `n`.
fn rem_pio2q(x: Quad) -> (i32, [Quad; 2]) {
    let pi_2_1 = q(REM_PIO2Q_C[0]);
    let pi_2_1t = q(REM_PIO2Q_C[1]);
    let hx = msw(x);
    let lx = lsw(x);
    let ix = hx & 0x7fff_ffff_ffff_ffff;
    if ix <= 0x3ffe_921f_b544_42d1 {
        return (0, [x, Quad::ZERO]);
    }
    if ix < 0x4000_2d97_c7f3_321d {
        if hx > 0 {
            let z = x - pi_2_1;
            let y0 = z - pi_2_1t;
            let y1 = (z - y0) - pi_2_1t;
            return (1, [y0, y1]);
        }
        let z = x + pi_2_1;
        let y0 = z + pi_2_1t;
        let y1 = (z - y0) + pi_2_1t;
        return (-1, [y0, y1]);
    }
    if ix >= 0x7fff_0000_0000_0000 {
        let y0 = x - x;
        return (0, [y0, y0]);
    }
    let exp = (ix >> 48) - 16383 - 23;
    let ixu = ix as u64;
    let tx = [
        f64::from((((ixu >> 25) & 0x7f_ffff) | 0x80_0000) as u32),
        f64::from(((ixu >> 1) & 0xff_ffff) as u32),
        f64::from((((ixu << 23) | (lx >> 41)) & 0xff_ffff) as u32),
        f64::from(((lx >> 17) & 0xff_ffff) as u32),
        f64::from(((lx << 7) & 0xff_ffff) as u32),
    ];
    let mut ty = [0.0_f64; 3];
    let nx = if (lx << 7) & 0xff_ffff != 0 { 5 } else { 4 };
    let n = kernel_rem_pio2(&tx, &mut ty, exp as i32, nx, 3);
    let t = Quad::from_f64(ty[1]) + Quad::from_f64(ty[2]);
    let w = Quad::from_f64(ty[0]);
    if hx >= 0 {
        let y0 = w + t;
        let y1 = t - (y0 - w);
        (n, [y0, y1])
    } else {
        let y0 = -(w + t);
        let y1 = -t - (y0 + w);
        (-n, [y0, y1])
    }
}

/// `cosq` (`libquadmath/math/cosq.c:49-83`).
#[must_use]
pub fn cosq(x: Quad) -> Quad {
    let ix = msw(x) & 0x7fff_ffff_ffff_ffff;
    if ix <= 0x3ffe_921f_b544_42d1 {
        return kernel_cosq(x, Quad::ZERO);
    }
    if ix >= 0x7fff_0000_0000_0000 {
        // errno = EDOM for an infinity has no effect on the value.
        return x - x;
    }
    let (n, y) = rem_pio2q(x);
    match n & 3 {
        0 => kernel_cosq(y[0], y[1]),
        1 => -kernel_sinq(y[0], y[1], true),
        2 => -kernel_cosq(y[0], y[1]),
        _ => kernel_sinq(y[0], y[1], true),
    }
}

/// `sinq` (`libquadmath/math/sinq.c:49-83`).
#[must_use]
pub fn sinq(x: Quad) -> Quad {
    let ix = msw(x) & 0x7fff_ffff_ffff_ffff;
    if ix <= 0x3ffe_921f_b544_42d1 {
        return kernel_sinq(x, Quad::ZERO, false);
    }
    if ix >= 0x7fff_0000_0000_0000 {
        return x - x;
    }
    let (n, y) = rem_pio2q(x);
    match n & 3 {
        0 => kernel_sinq(y[0], y[1], true),
        1 => kernel_cosq(y[0], y[1]),
        2 => -kernel_sinq(y[0], y[1], true),
        _ => -kernel_cosq(y[0], y[1]),
    }
}

/// `atanq` (`libquadmath/math/atanq.c:171-248`).
#[must_use]
pub fn atanq(x: Quad) -> Quad {
    let mut x = x;
    let w = x.to_bits();
    let w0 = (w >> 96) as u32;
    let sign = w0 & 0x8000_0000 != 0;
    let mut k = (w0 & 0x7fff_ffff) as i32;
    let tbl = |i: usize| q(ATANTBL[i]);
    if k >= 0x7fff_0000 {
        let w1 = (w >> 64) as u32;
        let w2 = (w >> 32) as u32;
        let w3 = w as u32;
        if ((k as u32) & 0xffff) | w1 | w2 | w3 != 0 {
            return x + x;
        }
        return if sign { -tbl(83) } else { tbl(83) };
    }
    if k <= 0x3fc5_0000 && q(ATAN_HUGE[0]) + x > Quad::ZERO {
        return x;
    }
    if k >= 0x4072_0000 {
        return if sign { -tbl(83) } else { tbl(83) };
    }
    if sign {
        x = -x;
    }
    let t;
    if k >= 0x4002_4800 {
        k = 83;
        t = Quad::from_f64(-1.0) / x;
    } else {
        k = fixtfsi(Quad::from_f64(8.0) * x + Quad::from_f64(0.25));
        let u = q(ATAN_EIGHTH[0]) * Quad::from(k);
        t = (x - u) / (Quad::ONE + x * u);
    }
    let pq = |i: usize| q(ATAN_PQ[i]);
    let u = t * t;
    let p = ((((pq(4) * u) + pq(3)) * u + pq(2)) * u + pq(1)) * u + pq(0);
    let qq = ((((u + pq(9)) * u + pq(8)) * u + pq(7)) * u + pq(6)) * u + pq(5);
    let u = t * u * p / qq + t;
    let u = tbl(k as usize) + u;
    if sign {
        -u
    } else {
        u
    }
}

/// `atan2q` (`libquadmath/math/atan2q.c:53-120`).
#[must_use]
pub fn atan2q(y: Quad, x: Quad) -> Quad {
    let tiny = q(ATAN2Q_C[0]);
    let pi_o_4 = q(ATAN2Q_C[1]);
    let pi_o_2 = q(ATAN2Q_C[2]);
    let pi = q(ATAN2Q_C[3]);
    let pi_lo = q(ATAN2Q_C[4]);
    let (hx, lx) = (msw(x), lsw(x));
    let ix = hx & 0x7fff_ffff_ffff_ffff;
    let (hy, ly) = (msw(y), lsw(y));
    let iy = hy & 0x7fff_ffff_ffff_ffff;
    let nz = |l: u64| ((l | l.wrapping_neg()) >> 63) as i64;
    if (ix | nz(lx)) > 0x7fff_0000_0000_0000
        || (iy | nz(ly)) > 0x7fff_0000_0000_0000
    {
        return x + y;
    }
    if (hx.wrapping_sub(0x3fff_0000_0000_0000) as u64 | lx) == 0 {
        return atanq(y);
    }
    let m = ((hy >> 63) & 1) | ((hx >> 62) & 2);
    if (iy as u64 | ly) == 0 {
        match m {
            0 | 1 => return y,
            2 => return pi + tiny,
            _ => return -pi - tiny,
        }
    }
    if (ix as u64 | lx) == 0 {
        return if hy < 0 {
            -pi_o_2 - tiny
        } else {
            pi_o_2 + tiny
        };
    }
    if ix == 0x7fff_0000_0000_0000 {
        let three = Quad::from(3);
        if iy == 0x7fff_0000_0000_0000 {
            return match m {
                0 => pi_o_4 + tiny,
                1 => -pi_o_4 - tiny,
                2 => three * pi_o_4 + tiny,
                _ => -three * pi_o_4 - tiny,
            };
        }
        return match m {
            0 => Quad::ZERO,
            1 => -Quad::ZERO,
            2 => pi + tiny,
            _ => -pi - tiny,
        };
    }
    if iy == 0x7fff_0000_0000_0000 {
        return if hy < 0 {
            -pi_o_2 - tiny
        } else {
            pi_o_2 + tiny
        };
    }
    let k = (iy - ix) >> 48;
    let z = if k > 120 {
        pi_o_2 + q(ATAN2Q_HALF[0]) * pi_lo
    } else if hx < 0 && k < -120 {
        Quad::ZERO
    } else {
        atanq((y / x).abs())
    };
    match m {
        0 => z,
        1 => from_words((msw(z) as u64) ^ SIGN64, lsw(z)),
        2 => pi - (z - pi_lo),
        _ => (z - pi_lo) - pi,
    }
}

#[cfg(test)]
#[path = "unit_tests/inline/quadmath.rs"]
mod tests;
