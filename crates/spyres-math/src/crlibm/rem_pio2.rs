// SPDX-License-Identifier: GPL-3.0-or-later
//! Payne-Hanek arbitrary-range `pi/2` reduction in 240-bit SCS arithmetic
//! transcribed from INRIA `crlibm 1.0beta4` (`rem_pio2_accurate.c`,
//! LGPL-2.1-or-later).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::too_many_lines
)]

use super::scs::{Scs, SCS_NB_WORDS, SCS_RADIX};
use super::tables::rem_pio2::{PIO2, TWO_OVER_PI};

/// Reduce `x` modulo `pi/2`: returns `(n, r)` such that `x == n * pi/2 + r`
/// with `|r| <= pi/4`.
pub(crate) fn rem_pio2_scs(x: &Scs) -> (i32, Scs) {
    if x.exception != 1.0 || x.index < -1 {
        return (0, *x);
    }

    let x0 = u64::from(x.h_word[0]);
    let x1 = u64::from(x.h_word[1]);
    let x2 = u64::from(x.h_word[2]);
    let mut r = [0_u64; SCS_NB_WORDS + 3];

    if x.index == -1 {
        r[2] = (TWO_OVER_PI[0] as u64) * x0;
        r[3] = (TWO_OVER_PI[0] as u64) * x1 + (TWO_OVER_PI[1] as u64) * x0;
        if x2 == 0 {
            for (i, slot) in r.iter_mut().enumerate().skip(4) {
                *slot = (TWO_OVER_PI[i - 3] as u64) * x1
                    + (TWO_OVER_PI[i - 2] as u64) * x0;
            }
        } else {
            for (i, slot) in r.iter_mut().enumerate().skip(4) {
                *slot = (TWO_OVER_PI[i - 4] as u64) * x2
                    + (TWO_OVER_PI[i - 3] as u64) * x1
                    + (TWO_OVER_PI[i - 2] as u64) * x0;
            }
        }
    } else if x.index == 0 {
        r[1] = (TWO_OVER_PI[0] as u64) * x0;
        r[2] = (TWO_OVER_PI[0] as u64) * x1 + (TWO_OVER_PI[1] as u64) * x0;
        if x2 == 0 {
            for (i, slot) in r.iter_mut().enumerate().skip(3) {
                *slot = (TWO_OVER_PI[i - 2] as u64) * x1
                    + (TWO_OVER_PI[i - 1] as u64) * x0;
            }
        } else {
            for (i, slot) in r.iter_mut().enumerate().skip(3) {
                *slot = (TWO_OVER_PI[i - 3] as u64) * x2
                    + (TWO_OVER_PI[i - 2] as u64) * x1
                    + (TWO_OVER_PI[i - 1] as u64) * x0;
            }
        }
    } else if x.index == 1 {
        r[0] = (TWO_OVER_PI[0] as u64) * x0;
        r[1] = (TWO_OVER_PI[0] as u64) * x1 + (TWO_OVER_PI[1] as u64) * x0;
        if x2 == 0 {
            for (i, slot) in r.iter_mut().enumerate().skip(2) {
                *slot = (TWO_OVER_PI[i - 1] as u64) * x1
                    + (TWO_OVER_PI[i] as u64) * x0;
            }
        } else {
            for (i, slot) in r.iter_mut().enumerate().skip(2) {
                *slot = (TWO_OVER_PI[i - 2] as u64) * x2
                    + (TWO_OVER_PI[i - 1] as u64) * x1
                    + (TWO_OVER_PI[i] as u64) * x0;
            }
        }
    } else if x.index == 2 {
        r[0] = (TWO_OVER_PI[0] as u64) * x1 + (TWO_OVER_PI[1] as u64) * x0;
        if x2 == 0 {
            for (i, slot) in r.iter_mut().enumerate().skip(1) {
                *slot = (TWO_OVER_PI[i] as u64) * x1
                    + (TWO_OVER_PI[i + 1] as u64) * x0;
            }
        } else {
            for (i, slot) in r.iter_mut().enumerate().skip(1) {
                *slot = (TWO_OVER_PI[i - 1] as u64) * x2
                    + (TWO_OVER_PI[i] as u64) * x1
                    + (TWO_OVER_PI[i + 1] as u64) * x0;
            }
        }
    } else {
        let ind = (x.index - 3) as usize;
        if x2 == 0 {
            for (i, slot) in r.iter_mut().enumerate() {
                *slot = (TWO_OVER_PI[ind + i + 1] as u64) * x1
                    + (TWO_OVER_PI[ind + i + 2] as u64) * x0;
            }
        } else {
            for (i, slot) in r.iter_mut().enumerate() {
                *slot = (TWO_OVER_PI[ind + i] as u64) * x2
                    + (TWO_OVER_PI[ind + i + 1] as u64) * x1
                    + (TWO_OVER_PI[ind + i + 2] as u64) * x0;
            }
        }
    }

    r[SCS_NB_WORDS + 1] += r[SCS_NB_WORDS + 2] >> 30;
    for i in (1..=(SCS_NB_WORDS + 1)).rev() {
        let tmp = r[i] >> 30;
        r[i - 1] += tmp;
        r[i] -= tmp << 30;
    }

    let mut n = r[0] as u32;
    let sign = if r[1] > u64::from(SCS_RADIX) / 2 {
        n = n.wrapping_add(1);
        for slot in &mut r[1..] {
            *slot = u64::from(!(*slot as u32) & 0x3fff_ffff);
        }
        -1
    } else {
        1
    };

    let start = if r[1] == 0 {
        if r[2] == 0 {
            3
        } else {
            2
        }
    } else {
        1
    };

    let mut h_word = [0_u32; SCS_NB_WORDS];
    for (j, slot) in h_word.iter_mut().enumerate() {
        *slot = r[start + j] as u32;
    }
    let reduced = Scs {
        h_word,
        exception: 1.0,
        index: -(start as i32),
        sign: sign * x.sign,
    };
    let result = PIO2.mul(reduced);
    let signed_n = ((x.sign as u32).wrapping_mul(n)).cast_signed();
    (signed_n, result)
}
