// SPDX-License-Identifier: GPL-3.0-or-later
//! Inverse sine/cosine routines (`asin_rz`, `acos_rd`, `asinpi_rz`,
//! `acospi_rd`) transcribed from INRIA `crlibm 1.0beta4` (`asincos.c`,
//! LGPL-2.1-or-later).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines
)]

use super::dd::{
    add12, add122, add122_cond, add12_cond, add212, add22, add22_cond,
    bits_dec, hi_i32, hi_u32, mul12, mul122, mul22, mul_add212, mul_add22,
    quieted, sqrt12_64_unfiltered, test_and_return_rd, test_and_return_rz,
    x86_default_nan,
};
use super::tables::asincos as tbl;
use super::td::{
    add133, add133_cond, add23, add233, add33, add33_cond, mul133, mul233,
    mul33, renormalize3, round_downwards3, round_towards_zero3, sqrt13,
};

#[inline]
fn abs_f64(x: f64) -> f64 {
    if x < 0.0 {
        -x
    } else {
        x
    }
}

#[inline]
fn asin_acos_domain_nan(x: f64) -> f64 {
    if x.is_nan() {
        quieted(x)
    } else {
        x86_default_nan()
    }
}

/// `p0_quick` (`asincos.c:32-107`).
#[inline]
fn p0_quick(x: f64, xhi: u32) -> (f64, f64) {
    if xhi < tbl::EXTRABOUND2 {
        let t2 = tbl::P0_QUICK_COEFF_3H * x;
        let t1 = x * x;
        let t3 = t1 * t2;
        return add12(x, t3);
    }

    let (pow2h, pow2m) = mul12(x, x);
    let mut t15 = tbl::P0_QUICK_COEFF_5H;
    if xhi > tbl::EXTRABOUND {
        let t1 = tbl::P0_QUICK_COEFF_19H;
        let t2 = t1 * pow2h;
        let t3 = tbl::P0_QUICK_COEFF_17H + t2;
        let t4 = t3 * pow2h;
        let t5 = tbl::P0_QUICK_COEFF_15H + t4;
        let t6 = t5 * pow2h;
        let t7 = tbl::P0_QUICK_COEFF_13H + t6;
        let t8 = t7 * pow2h;
        let t9 = tbl::P0_QUICK_COEFF_11H + t8;
        let t10 = t9 * pow2h;
        let t11 = tbl::P0_QUICK_COEFF_9H + t10;
        let t12 = t11 * pow2h;
        let t13 = tbl::P0_QUICK_COEFF_7H + t12;
        let t14 = t13 * pow2h;
        t15 += t14;
    }

    let t16 = t15 * pow2h;
    let (t17h, t17m) = add12(tbl::P0_QUICK_COEFF_3H, t16);
    let (t18h, t18m) = mul122(x, pow2h, pow2m);
    let (t19h, t19m) = mul22(t17h, t17m, t18h, t18m);
    add122(x, t19h, t19m)
}

/// `p_quick` (`asincos.c:109-161`).
#[inline]
fn p_quick(x: f64, index: usize) -> (f64, f64) {
    let base = 16 * index;
    let m = &tbl::ASIN_POLY_QUICK_MIDDLE_TBL;
    let t1 = m[base + 15];
    let t2 = t1 * x;
    let t3 = m[base + 14] + t2;
    let t4 = t3 * x;
    let t5 = m[base + 13] + t4;
    let t6 = t5 * x;
    let t7 = m[base + 12] + t6;
    let t8 = t7 * x;
    let t9 = m[base + 11] + t8;
    let t10 = t9 * x;
    let t11 = m[base + 10] + t10;
    let t12 = t11 * x;
    let t13 = m[base + 9] + t12;
    let t14 = t13 * x;
    let t15 = m[base + 8] + t14;
    let t16 = t15 * x;
    let t17 = m[base + 7] + t16;
    let t18 = t17 * x;
    let t19 = m[base + 6] + t18;
    let t20 = t19 * x;
    let (t21h, t21m) = add12(m[base + 5], t20);
    let (t22h, t22m) = mul_add212(m[base + 3], m[base + 4], x, t21h, t21m);
    mul_add212(m[base + 1], m[base + 2], x, t22h, t22m)
}

/// `p9_quick` (`asincos.c:165-222`).
#[inline]
fn p9_quick(x: f64) -> (f64, f64) {
    let t1 = tbl::P9_QUICK_COEFF_11H;
    let t2 = t1 * x;
    let t3 = tbl::P9_QUICK_COEFF_10H + t2;
    let t4 = t3 * x;
    let t5 = tbl::P9_QUICK_COEFF_9H + t4;
    let t6 = t5 * x;
    let t7 = tbl::P9_QUICK_COEFF_8H + t6;
    let t8 = t7 * x;
    let t9 = tbl::P9_QUICK_COEFF_7H + t8;
    let t10 = t9 * x;
    let t11 = tbl::P9_QUICK_COEFF_6H + t10;
    let t12 = t11 * x;
    let t13 = tbl::P9_QUICK_COEFF_5H + t12;
    let t14 = t13 * x;
    let t15 = tbl::P9_QUICK_COEFF_4H + t14;
    let t16 = t15 * x;
    let t17 = tbl::P9_QUICK_COEFF_3H + t16;
    let t18 = t17 * x;
    let t19 = tbl::P9_QUICK_COEFF_2H + t18;
    let t20 = t19 * x;
    let (t21h, t21m) = add12(tbl::P9_QUICK_COEFF_1H, t20);
    let (t22h, t22m) = mul122(x, t21h, t21m);
    add122(tbl::P9_QUICK_COEFF_0H, t22h, t22m)
}

/// `p0_accu` (`asincos.c:226-309`).
fn p0_accu(x: f64) -> (f64, f64, f64) {
    #[cfg(test)]
    super::mark_accurate_phase();
    let (pow2h, pow2m) = mul12(x, x);

    let t1 = tbl::P0_ACCU_COEFF_37H;
    let t2 = t1 * pow2h;
    let t3 = tbl::P0_ACCU_COEFF_35H + t2;
    let t4 = t3 * pow2h;
    let t5 = tbl::P0_ACCU_COEFF_33H + t4;
    let t6 = t5 * pow2h;
    let (t7h, t7m) = add12(tbl::P0_ACCU_COEFF_31H, t6);
    let (t8h, t8m) = mul22(t7h, t7m, pow2h, pow2m);
    let (t9h, t9m) = add122(tbl::P0_ACCU_COEFF_29H, t8h, t8m);
    let (t10h, t10m) = mul22(t9h, t9m, pow2h, pow2m);
    let (t11h, t11m) = add122(tbl::P0_ACCU_COEFF_27H, t10h, t10m);
    let (t12h, t12m) = mul22(t11h, t11m, pow2h, pow2m);
    let (t13h, t13m) = add122(tbl::P0_ACCU_COEFF_25H, t12h, t12m);
    let (t14h, t14m) = mul22(t13h, t13m, pow2h, pow2m);
    let (t15h, t15m) = add122(tbl::P0_ACCU_COEFF_23H, t14h, t14m);
    let (t16h, t16m) = mul22(t15h, t15m, pow2h, pow2m);
    let (t17h, t17m) = add122(tbl::P0_ACCU_COEFF_21H, t16h, t16m);
    let (t18h, t18m) = mul22(t17h, t17m, pow2h, pow2m);
    let (t19h, t19m) = add122(tbl::P0_ACCU_COEFF_19H, t18h, t18m);
    let (t20h, t20m) = mul22(t19h, t19m, pow2h, pow2m);
    let (t21h, t21m) = add122(tbl::P0_ACCU_COEFF_17H, t20h, t20m);
    let (t22h, t22m) = mul22(t21h, t21m, pow2h, pow2m);
    let (t23h, t23m) = add122(tbl::P0_ACCU_COEFF_15H, t22h, t22m);
    let (t24h, t24m) = mul_add22(
        tbl::P0_ACCU_COEFF_13H,
        tbl::P0_ACCU_COEFF_13M,
        pow2h,
        pow2m,
        t23h,
        t23m,
    );
    let (t25h, t25m) = mul_add22(
        tbl::P0_ACCU_COEFF_11H,
        tbl::P0_ACCU_COEFF_11M,
        pow2h,
        pow2m,
        t24h,
        t24m,
    );
    let (t26h, t26m) = mul_add22(
        tbl::P0_ACCU_COEFF_9H,
        tbl::P0_ACCU_COEFF_9M,
        pow2h,
        pow2m,
        t25h,
        t25m,
    );
    let (t27h, t27m) = mul22(t26h, t26m, pow2h, pow2m);
    let (t28h, t28m, t28l) =
        add23(tbl::P0_ACCU_COEFF_7H, tbl::P0_ACCU_COEFF_7M, t27h, t27m);
    let (t29h, t29m, t29l) = mul233(pow2h, pow2m, t28h, t28m, t28l);
    let (t30h, t30m, t30l) = add233(
        tbl::P0_ACCU_COEFF_5H,
        tbl::P0_ACCU_COEFF_5M,
        t29h,
        t29m,
        t29l,
    );
    let (t31h, t31m, t31l) = mul233(pow2h, pow2m, t30h, t30m, t30l);
    let (t32h, t32m, t32l) = add233(
        tbl::P0_ACCU_COEFF_3H,
        tbl::P0_ACCU_COEFF_3M,
        t31h,
        t31m,
        t31l,
    );
    let (t33h, t33m, t33l) = mul233(pow2h, pow2m, t32h, t32m, t32l);
    let (t34h, t34m, t34l) = add133(tbl::P0_ACCU_COEFF_1H, t33h, t33m, t33l);
    let (t35h, t35m, t35l) = mul133(x, t34h, t34m, t34l);
    renormalize3(t35h, t35m, t35l)
}

/// `p_accu` (`asincos.c:312-399`).
fn p_accu(x: f64, index: usize) -> (f64, f64, f64) {
    #[cfg(test)]
    super::mark_accurate_phase();
    let base = 32 * index;
    let m = &tbl::ASIN_POLY_ACCU_MIDDLE_TBL;
    let t1 = m[base + 31];
    let t2 = t1 * x;
    let t3 = m[base + 30] + t2;
    let t4 = t3 * x;
    let t5 = m[base + 29] + t4;
    let t6 = t5 * x;
    let t7 = m[base + 28] + t6;
    let t8 = t7 * x;
    let t9 = m[base + 27] + t8;
    let t10 = t9 * x;
    let t11 = m[base + 26] + t10;
    let t12 = t11 * x;
    let t13 = m[base + 25] + t12;
    let t14 = t13 * x;
    let t15 = m[base + 24] + t14;
    let t16 = t15 * x;
    let (t17h, t17m) = add12(m[base + 23], t16);
    let (t18h, t18m) = mul122(x, t17h, t17m);
    let (t19h, t19m) = add122(m[base + 22], t18h, t18m);
    let (t20h, t20m) = mul122(x, t19h, t19m);
    let (t21h, t21m) = add122(m[base + 21], t20h, t20m);
    let (t22h, t22m) = mul122(x, t21h, t21m);
    let (t23h, t23m) = add122(m[base + 20], t22h, t22m);
    let (t24h, t24m) = mul122(x, t23h, t23m);
    let (t25h, t25m) = add122(m[base + 19], t24h, t24m);
    let (t26h, t26m) = mul122(x, t25h, t25m);
    let (t27h, t27m) = add122(m[base + 18], t26h, t26m);
    let (t28h, t28m) = mul_add212(m[base + 16], m[base + 17], x, t27h, t27m);
    let (t29h, t29m) = mul_add212(m[base + 14], m[base + 15], x, t28h, t28m);
    let (t30h, t30m) = mul_add212(m[base + 12], m[base + 13], x, t29h, t29m);
    let (t31h, t31m) = mul_add212(m[base + 10], m[base + 11], x, t30h, t30m);
    let (t32h, t32m) = mul_add212(m[base + 8], m[base + 9], x, t31h, t31m);
    let (t33h, t33m) = mul_add212(m[base + 6], m[base + 7], x, t32h, t32m);
    let (t34h, t34m) = mul122(x, t33h, t33m);
    let (t35h, t35m, t35l) = add23(m[base + 4], m[base + 5], t34h, t34m);
    let (t36h, t36m, t36l) = mul133(x, t35h, t35m, t35l);
    let (t37h, t37m, t37l) = add233(m[base + 2], m[base + 3], t36h, t36m, t36l);
    let (t38h, t38m, t38l) = mul133(x, t37h, t37m, t37l);
    let (t39h, t39m, t39l) = add233(m[base], m[base + 1], t38h, t38m, t38l);
    renormalize3(t39h, t39m, t39l)
}

/// `p9_accu` (`asincos.c:402-483`).
fn p9_accu(x: f64) -> (f64, f64, f64) {
    #[cfg(test)]
    super::mark_accurate_phase();
    let t1 = tbl::P9_ACCU_COEFF_20H;
    let t2 = t1 * x;
    let t3 = tbl::P9_ACCU_COEFF_19H + t2;
    let t4 = t3 * x;
    let t5 = tbl::P9_ACCU_COEFF_18H + t4;
    let t6 = t5 * x;
    let t7 = tbl::P9_ACCU_COEFF_17H + t6;
    let t8 = t7 * x;
    let t9 = tbl::P9_ACCU_COEFF_16H + t8;
    let t10 = t9 * x;
    let t11 = tbl::P9_ACCU_COEFF_15H + t10;
    let t12 = t11 * x;
    let t13 = tbl::P9_ACCU_COEFF_14H + t12;
    let t14 = t13 * x;
    let t15 = tbl::P9_ACCU_COEFF_13H + t14;
    let t16 = t15 * x;
    let (t17h, t17m) = add12(tbl::P9_ACCU_COEFF_12H, t16);
    let (t18h, t18m) = mul122(x, t17h, t17m);
    let (t19h, t19m) = add122(tbl::P9_ACCU_COEFF_11H, t18h, t18m);
    let (t20h, t20m) = mul122(x, t19h, t19m);
    let (t21h, t21m) = add122(tbl::P9_ACCU_COEFF_10H, t20h, t20m);
    let (t22h, t22m) = mul122(x, t21h, t21m);
    let (t23h, t23m) = add122(tbl::P9_ACCU_COEFF_9H, t22h, t22m);
    let (t24h, t24m) = mul122(x, t23h, t23m);
    let (t25h, t25m) = add122(tbl::P9_ACCU_COEFF_8H, t24h, t24m);
    let (t26h, t26m) =
        mul_add212(tbl::P9_ACCU_COEFF_7H, tbl::P9_ACCU_COEFF_7M, x, t25h, t25m);
    let (t27h, t27m) =
        mul_add212(tbl::P9_ACCU_COEFF_6H, tbl::P9_ACCU_COEFF_6M, x, t26h, t26m);
    let (t28h, t28m) =
        mul_add212(tbl::P9_ACCU_COEFF_5H, tbl::P9_ACCU_COEFF_5M, x, t27h, t27m);
    let (t29h, t29m) =
        mul_add212(tbl::P9_ACCU_COEFF_4H, tbl::P9_ACCU_COEFF_4M, x, t28h, t28m);
    let (t30h, t30m) =
        mul_add212(tbl::P9_ACCU_COEFF_3H, tbl::P9_ACCU_COEFF_3M, x, t29h, t29m);
    let (t31h, t31m) =
        mul_add212(tbl::P9_ACCU_COEFF_2H, tbl::P9_ACCU_COEFF_2M, x, t30h, t30m);
    let (t32h, t32m) = mul122(x, t31h, t31m);
    let (t33h, t33m, t33l) =
        add23(tbl::P9_ACCU_COEFF_1H, tbl::P9_ACCU_COEFF_1M, t32h, t32m);
    let (t34h, t34m, t34l) = mul133(x, t33h, t33m, t33l);
    let (t35h, t35m, t35l) = add233(
        tbl::P9_ACCU_COEFF_0H,
        tbl::P9_ACCU_COEFF_0M,
        t34h,
        t34m,
        t34l,
    );
    renormalize3(t35h, t35m, t35l)
}

/// Arcsine rounded toward zero (`asin_rz`, `asincos.c:1142-1357`).
#[must_use]
pub fn asin_rz(x: f64) -> f64 {
    let z_sq = 1.0 + x * x;
    let xabs = abs_f64(x);
    let xdb_hi = hi_u32(x) & 0x7fff_ffff;

    if xdb_hi < tbl::ASINSIMPLEBOUND {
        return x;
    }
    if xdb_hi >= 0x3ff0_0000 {
        if x == 1.0 {
            return tbl::PIHALFH;
        }
        if x == -1.0 {
            return -tbl::PIHALFH;
        }
        return asin_acos_domain_nan(x);
    }

    let mut index = ((0x000f_0000 & hi_i32(z_sq)) >> 16) as usize;
    if index == 0 {
        let (asinh, asinm) = p0_quick(x, xdb_hi);
        if let Some(res) = test_and_return_rz(asinh, asinm, tbl::RDROUNDCST) {
            return res;
        }
        let (ah, am, al) = p0_accu(x);
        return round_towards_zero3(ah, am, al);
    }

    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    index -= 1;
    if (index & 0x8) != 0 {
        let z = xabs - tbl::MI_9;
        let zp = 2.0 * (1.0 - xabs);

        let (mut p9h, mut p9m) = p9_quick(z);
        p9h = -p9h;
        p9m = -p9m;
        let (sqrh, sqrm) = sqrt12_64_unfiltered(zp);
        let (t1h, t1m) = mul22(sqrh, sqrm, p9h, p9m);
        let (mut asinh, mut asinm) =
            add22(tbl::PIHALFH, tbl::PIHALFM, t1h, t1m);
        asinh *= sign;
        asinm *= sign;
        if let Some(res) = test_and_return_rz(asinh, asinm, tbl::RDROUNDCST) {
            return res;
        }

        let (mut p9h, mut p9m, mut p9l) = p9_accu(z);
        p9h = -p9h;
        p9m = -p9m;
        p9l = -p9l;
        let (sqrh, sqrm, sqrl) = sqrt13(zp);
        let (t1h, t1m, t1l) = mul33(sqrh, sqrm, sqrl, p9h, p9m, p9l);
        let (ah_over, am_over, al_over) =
            add33(tbl::PIHALFH, tbl::PIHALFM, tbl::PIHALFL, t1h, t1m, t1l);
        let (ah, am, al) = renormalize3(ah_over, am_over, al_over);
        return round_towards_zero3(ah * sign, am * sign, al * sign);
    }

    let z = xabs - tbl::ASIN_POLY_QUICK_MIDDLE_TBL[16 * index];
    let (mut asinh, mut asinm) = p_quick(z, index);
    asinh *= sign;
    asinm *= sign;
    if let Some(res) = test_and_return_rz(asinh, asinm, tbl::RDROUNDCST) {
        return res;
    }

    if x == tbl::ASINBADCASEX {
        return tbl::ASINBADCASEYRD;
    }

    let (ah, am, al) = p_accu(z, index);
    round_towards_zero3(ah * sign, am * sign, al * sign)
}

/// Arccosine rounded toward -infinity (`acos_rd`, `asincos.c:1920-2206`).
#[must_use]
pub fn acos_rd(x: f64) -> f64 {
    let z_sq = 1.0 + x * x;
    let xabs = abs_f64(x);
    let xdb_hi = hi_u32(x) & 0x7fff_ffff;

    if xdb_hi < tbl::ACOSSIMPLEBOUND {
        let (acosh, acosm) = add212(tbl::PIHALFH, tbl::PIHALFM, -x);
        if acosm > 0.0 {
            return acosh;
        }
        return bits_dec(acosh);
    }
    if xdb_hi >= 0x3ff0_0000 {
        if x == 1.0 {
            return 0.0;
        }
        if x == -1.0 {
            return tbl::PIH;
        }
        return asin_acos_domain_nan(x);
    }

    let mut index = ((0x000f_0000 & hi_i32(z_sq)) >> 16) as usize;
    if index == 0 {
        let (asinh, asinm) = p0_quick(x, xdb_hi);
        let (acosh, acosm) = add22(tbl::PIHALFH, tbl::PIHALFM, -asinh, -asinm);
        if let Some(res) = test_and_return_rd(acosh, acosm, tbl::RDROUNDCST) {
            return res;
        }

        let (asinh, asinm, asinl) = p0_accu(x);
        let (over_h, over_m, over_l) = add33(
            tbl::PIHALFH,
            tbl::PIHALFM,
            tbl::PIHALFL,
            -asinh,
            -asinm,
            -asinl,
        );
        let (acosh, acosm, acosl) = renormalize3(over_h, over_m, over_l);
        return round_downwards3(acosh, acosm, acosl);
    }

    index -= 1;
    if (index & 0x8) != 0 {
        let z = xabs - tbl::MI_9;
        let zp = 2.0 * (1.0 - xabs);

        let (p9h, p9m) = p9_quick(z);
        let (sqrh, sqrm) = sqrt12_64_unfiltered(zp);
        let (t1h, t1m) = mul22(sqrh, sqrm, p9h, p9m);
        let (acosh, acosm) = if x > 0.0 {
            (t1h, t1m)
        } else {
            add22(tbl::PIH, tbl::PIM, -t1h, -t1m)
        };
        if let Some(res) = test_and_return_rd(acosh, acosm, tbl::RDROUNDCST) {
            return res;
        }

        let (p9h, p9m, p9l) = p9_accu(z);
        let (sqrh, sqrm, sqrl) = sqrt13(zp);
        let (t1h, t1m, t1l) = mul33(sqrh, sqrm, sqrl, p9h, p9m, p9l);
        let (acosh, acosm, acosl) = if x > 0.0 {
            renormalize3(t1h, t1m, t1l)
        } else {
            let (over_h, over_m, over_l) =
                add33(tbl::PIH, tbl::PIM, tbl::PIL, -t1h, -t1m, -t1l);
            renormalize3(over_h, over_m, over_l)
        };
        return round_downwards3(acosh, acosm, acosl);
    }

    let z = xabs - tbl::ASIN_POLY_QUICK_MIDDLE_TBL[16 * index];
    let (mut asinh, mut asinm) = p_quick(z, index);
    if x > 0.0 {
        asinh = -asinh;
        asinm = -asinm;
    }
    let (acosh, acosm) = add22_cond(tbl::PIHALFH, tbl::PIHALFM, asinh, asinm);
    if let Some(res) = test_and_return_rd(acosh, acosm, tbl::RDROUNDCST) {
        return res;
    }

    let (mut asinh, mut asinm, mut asinl) = p_accu(z, index);
    if x > 0.0 {
        asinh = -asinh;
        asinm = -asinm;
        asinl = -asinl;
    }
    let (over_h, over_m, over_l) = add33_cond(
        tbl::PIHALFH,
        tbl::PIHALFM,
        tbl::PIHALFL,
        asinh,
        asinm,
        asinl,
    );
    let (acosh, acosm, acosl) = renormalize3(over_h, over_m, over_l);
    round_downwards3(acosh, acosm, acosl)
}

/// `acos(x) / pi` rounded toward -infinity (`acospi_rd`, `asincos.c:2488-2768`).
#[must_use]
pub fn acospi_rd(x: f64) -> f64 {
    let z_sq = 1.0 + x * x;
    let xabs = abs_f64(x);
    let xdb_hi = hi_u32(x) & 0x7fff_ffff;

    if xdb_hi < tbl::ACOSPISIMPLEBOUND {
        if x <= 0.0 {
            return 0.5;
        }
        return tbl::HALFMINUSHALFULP;
    }
    if xdb_hi >= 0x3ff0_0000 {
        if x == 1.0 {
            return 0.0;
        }
        if x == -1.0 {
            return 1.0;
        }
        return asin_acos_domain_nan(x);
    }

    let mut index = ((0x000f_0000 & hi_i32(z_sq)) >> 16) as usize;
    if index == 0 {
        let (asinh, asinm) = p0_quick(x, xdb_hi);
        let (asinpih, asinpim) =
            mul22(tbl::MRECPRPIH, tbl::MRECPRPIM, asinh, asinm);
        let (acosh, acosm) = add122(0.5, asinpih, asinpim);
        if let Some(res) = test_and_return_rd(acosh, acosm, tbl::RDROUNDCST) {
            return res;
        }

        let (asinh, asinm, asinl) = p0_accu(x);
        let (asinpih, asinpim, asinpil) = mul33(
            tbl::MRECPRPIH,
            tbl::MRECPRPIM,
            tbl::MRECPRPIL,
            asinh,
            asinm,
            asinl,
        );
        let (over_h, over_m, over_l) = add133(0.5, asinpih, asinpim, asinpil);
        let (acosh, acosm, acosl) = renormalize3(over_h, over_m, over_l);
        return round_downwards3(acosh, acosm, acosl);
    }

    index -= 1;
    if (index & 0x8) != 0 {
        let z = xabs - tbl::MI_9;
        let zp = 2.0 * (1.0 - xabs);

        let (p9h, p9m) = p9_quick(z);
        let (sqrh, sqrm) = sqrt12_64_unfiltered(zp);
        let (t1h, t1m) = mul22(sqrh, sqrm, p9h, p9m);
        let (t2h, t2m) = mul22(tbl::RECPRPIH, tbl::RECPRPIM, t1h, t1m);
        let (acosh, acosm) = if x > 0.0 {
            (t2h, t2m)
        } else {
            add122(1.0, -t2h, -t2m)
        };
        if let Some(res) = test_and_return_rd(acosh, acosm, tbl::RDROUNDCST) {
            return res;
        }

        let (p9h, p9m, p9l) = p9_accu(z);
        let (sqrh, sqrm, sqrl) = sqrt13(zp);
        let (t1h, t1m, t1l) = mul33(sqrh, sqrm, sqrl, p9h, p9m, p9l);
        let (t2h, t2m, t2l) =
            mul33(tbl::RECPRPIH, tbl::RECPRPIM, tbl::RECPRPIL, t1h, t1m, t1l);
        let (acosh, acosm, acosl) = if x > 0.0 {
            renormalize3(t2h, t2m, t2l)
        } else {
            let (over_h, over_m, over_l) = add133(1.0, -t2h, -t2m, -t2l);
            renormalize3(over_h, over_m, over_l)
        };
        return round_downwards3(acosh, acosm, acosl);
    }

    let z = xabs - tbl::ASIN_POLY_QUICK_MIDDLE_TBL[16 * index];
    let (mut asinh, mut asinm) = p_quick(z, index);
    if x > 0.0 {
        asinh = -asinh;
        asinm = -asinm;
    }
    let (asinpih, asinpim) = mul22(tbl::RECPRPIH, tbl::RECPRPIM, asinh, asinm);
    let (acosh, acosm) = add122_cond(0.5, asinpih, asinpim);
    if let Some(res) = test_and_return_rd(acosh, acosm, tbl::RDROUNDCST) {
        return res;
    }

    let (mut asinh, mut asinm, mut asinl) = p_accu(z, index);
    if x > 0.0 {
        asinh = -asinh;
        asinm = -asinm;
        asinl = -asinl;
    }
    let (asinpih, asinpim, asinpil) = mul33(
        tbl::RECPRPIH,
        tbl::RECPRPIM,
        tbl::RECPRPIL,
        asinh,
        asinm,
        asinl,
    );
    let (over_h, over_m, over_l) = add133_cond(0.5, asinpih, asinpim, asinpil);
    let (acosh, acosm, acosl) = renormalize3(over_h, over_m, over_l);
    round_downwards3(acosh, acosm, acosl)
}

/// `asin(x) / pi` rounded toward zero (`asinpi_rz`, `asincos.c:4139-4487`).
#[must_use]
pub fn asinpi_rz(x: f64) -> f64 {
    let z_sq = 1.0 + x * x;
    let xabs = abs_f64(x);
    let xdb_hi = hi_u32(x) & 0x7fff_ffff;

    if xdb_hi < tbl::ASINPISIMPLEBOUND {
        if x == 0.0 {
            return x;
        }
        if xdb_hi >= tbl::ASINPINOSUBNORMALBOUND {
            let (pih, pim) = mul122(x, tbl::RECPRPIH, tbl::RECPRPIM);
            if let Some(res) =
                test_and_return_rz(pih, pim, tbl::RDROUNDCSTASINPI)
            {
                return res;
            }
            let (oh, om, ol) =
                mul133(x, tbl::RECPRPIH, tbl::RECPRPIM, tbl::RECPRPIL);
            let (ph, pm, pl) = renormalize3(oh, om, ol);
            return round_towards_zero3(ph, pm, pl);
        }

        let x_scaled = x * tbl::TWO1000;
        let (oh, om, ol) =
            mul133(x_scaled, tbl::RECPRPIH, tbl::RECPRPIM, tbl::RECPRPIL);
        let (pih, pim, pil) = renormalize3(oh, om, ol);

        let asinh_sub = pih * tbl::TWOM1000;
        let temp1 = asinh_sub * tbl::TWO1000;
        let deltatemp = pih - temp1;
        let (temp2h, temp2l) = add12_cond(deltatemp, pim);
        let temp3 = temp2l + pil;
        let (deltah, _deltal) = add12(temp2h, temp3);
        if (x > 0.0) ^ (deltah < 0.0) {
            return asinh_sub;
        }
        return bits_dec(asinh_sub);
    }
    if xdb_hi >= 0x3ff0_0000 {
        if x == 1.0 {
            return 0.5;
        }
        if x == -1.0 {
            return -0.5;
        }
        return asin_acos_domain_nan(x);
    }

    let mut index = ((0x000f_0000 & hi_i32(z_sq)) >> 16) as usize;
    if index == 0 {
        let (asinh, asinm) = p0_quick(x, xdb_hi);
        let (asinpih, asinpim) =
            mul22(asinh, asinm, tbl::RECPRPIH, tbl::RECPRPIM);
        if let Some(res) = test_and_return_rz(asinpih, asinpim, tbl::RDROUNDCST)
        {
            return res;
        }

        let (asinh, asinm, asinl) = p0_accu(x);
        let (over_h, over_m, over_l) = mul33(
            asinh,
            asinm,
            asinl,
            tbl::RECPRPIH,
            tbl::RECPRPIM,
            tbl::RECPRPIL,
        );
        let (asinpih, asinpim, asinpil) = renormalize3(over_h, over_m, over_l);
        return round_towards_zero3(asinpih, asinpim, asinpil);
    }

    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    index -= 1;
    if (index & 0x8) != 0 {
        let z = xabs - tbl::MI_9;
        let zp = 2.0 * (1.0 - xabs);

        let (mut p9h, mut p9m) = p9_quick(z);
        p9h = -p9h;
        p9m = -p9m;
        let (sqrh, sqrm) = sqrt12_64_unfiltered(zp);
        let (t1h, t1m) = mul22(sqrh, sqrm, p9h, p9m);
        let (t2h, t2m) = mul22(t1h, t1m, tbl::RECPRPIH, tbl::RECPRPIM);
        let (mut asinpih, mut asinpim) = add122(0.5, t2h, t2m);
        asinpih *= sign;
        asinpim *= sign;
        if let Some(res) = test_and_return_rz(asinpih, asinpim, tbl::RDROUNDCST)
        {
            return res;
        }

        let (mut p9h, mut p9m, mut p9l) = p9_accu(z);
        p9h = -p9h;
        p9m = -p9m;
        p9l = -p9l;
        let (sqrh, sqrm, sqrl) = sqrt13(zp);
        let (t1h, t1m, t1l) = mul33(sqrh, sqrm, sqrl, p9h, p9m, p9l);
        let (t2h, t2m, t2l) =
            mul33(t1h, t1m, t1l, tbl::RECPRPIH, tbl::RECPRPIM, tbl::RECPRPIL);
        let (over_h, over_m, over_l) = add133(0.5, t2h, t2m, t2l);
        let (asinpih, asinpim, asinpil) = renormalize3(over_h, over_m, over_l);
        return sign * round_towards_zero3(asinpih, asinpim, asinpil);
    }

    let z = xabs - tbl::ASIN_POLY_QUICK_MIDDLE_TBL[16 * index];
    let (asinh, asinm) = p_quick(z, index);
    let (mut asinpih, mut asinpim) =
        mul22(asinh, asinm, tbl::RECPRPIH, tbl::RECPRPIM);
    asinpih *= sign;
    asinpim *= sign;
    if let Some(res) = test_and_return_rz(asinpih, asinpim, tbl::RDROUNDCST) {
        return res;
    }

    let (asinh, asinm, asinl) = p_accu(z, index);
    let (over_h, over_m, over_l) = mul33(
        asinh,
        asinm,
        asinl,
        tbl::RECPRPIH,
        tbl::RECPRPIM,
        tbl::RECPRPIL,
    );
    let (asinpih, asinpim, asinpil) = renormalize3(over_h, over_m, over_l);
    sign * round_towards_zero3(asinpih, asinpim, asinpil)
}
