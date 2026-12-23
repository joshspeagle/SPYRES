// SPDX-License-Identifier: GPL-3.0-or-later
//! Kurucz partition functions and ionization fractions from
//! `stella/vladsf/pfsaha.f` (`#172`). Single-precision constants and
//! left-associative `T2000` evaluation are preserved verbatim (`#2144`).

#![allow(
    clippy::many_single_char_names,
    clippy::cast_sign_loss,
    clippy::excessive_precision,
    clippy::missing_panics_doc
)]

use spyres_math::crlibm::exp_rn;
use spyres_math::powi_f90;

use crate::pfsaha_tables::{
    EAL1, EB1, EC1, EC2, ECA1, ECA2, EHE1, EHE2, EHYD, EK1, EMG1, EMG2, ENA1,
    EO1, ESI1, ESI2, GAL1, GB1, GC1, GC2, GCA1, GCA2, GHE1, GHE2, GHYD, GK1,
    GMG1, GMG2, GNA1, GO1, GSI1, GSI2, LOCZ, NNN, SCALE,
};
use crate::xronf_math::r4;

/// Evaluate `stella/vladsf/pfsaha.f::PFSAHA`.
///
/// Modes:
/// - `1`: ionization fraction / partition function
/// - `2`: ionization fraction
/// - `3`: partition function
/// - `4`: number of electrons produced
/// - `mode + 10`: fill `answer[0..nion]` for ions `1..=nion`.
#[allow(clippy::too_many_lines)]
pub fn pfsaha(
    iz: i32,
    nion: i32,
    mode: i32,
    t: f64,
    p: f64,
    xne: f64,
    answer: &mut [f64],
) {
    const BC: f64 = 1.380_626e-16;
    const H: f64 = 6.626_205e-27;
    const C: f64 = 2.997_925e+10;
    const EVTOERG: f64 = 1.602_2e-12;
    const CF_CONST: f64 = 2.414_8e15;

    let tk = BC * t;
    let tkev = tk / EVTOERG;
    let hckt = H * C / tk;

    let mut mode1 = mode;
    let mut part = [1.0_f64; 6];
    let mut f = [0.0_f64; 6];
    let mut ip = [0.0_f64; 6];
    let mut potlo = [0.0_f64; 6];
    if mode1 > 10 {
        mode1 -= 10;
    }

    // Lowering of ionization potential in volts for unit Z_eff (`pfsaha.f:556-563`).
    let mut charge = xne * r4(2.0);
    let excess = r4(2.0) * xne - p / tk;
    if excess > 0.0 {
        charge += r4(2.0) * excess;
    }
    if charge == 0.0 {
        charge = 1.0;
    }
    let debye = (tk / r4(2.8965e-18) / charge).sqrt();
    let potlow = (r4(1.44e-7) / debye).min(1.0);
    let mut tv = tkev;

    let (mut n_base, nions) = if iz <= 28 {
        let n0 = LOCZ[iz as usize - 1];
        (n0, LOCZ[iz as usize] - n0)
    } else {
        ((3 * iz + 54) as usize, 3usize)
    };
    let (n_base_eff, nions_eff) = if iz == 6 {
        (354usize, 6usize)
    } else if iz == 7 {
        (360usize, 6usize)
    } else {
        (n_base, nions)
    };
    n_base = n_base_eff;
    let nion2 = ((nion + 2) as usize).min(nions_eff);
    let mut n = n_base - 1;

    let eval_d1_branch = |ion: usize,
                          g: f64,
                          d1: f64,
                          potlo_ion: f64,
                          ip_ion: f64,
                          part: &mut [f64; 6],
                          tv: &mut f64| {
        let d2 = potlo_ion / *tv;
        let z = f64::from(i32::try_from(ion).expect("ion fits i32"));
        let c13595 = r4(13.595);
        let third = r4(1.0_f32 / 3.0_f32);
        let eighteenth = r4(1.0_f32 / 18.0_f32);
        let f120 = r4(120.0);
        let t2 = (c13595 * z * z / *tv / d2).sqrt();
        let t1 = (c13595 * z * z / *tv / d1).sqrt();
        let term2 = powi_f90(t2, 3)
            * (third + (1.0 - (0.5 + (eighteenth + d2 / f120) * d2) * d2) * d2);
        let term1 = powi_f90(t1, 3)
            * (third + (1.0 - (0.5 + (eighteenth + d1 / f120) * d1) * d1) * d1);
        part[ion - 1] += g * exp_rn(-ip_ion / *tv) * (term2 - term1);
        *tv = tkev;
    };

    for ion in 1..=nion2 {
        let z = f64::from(i32::try_from(ion).expect("ion fits i32"));
        potlo[ion - 1] = potlow * z;
        n += 1;
        let col = (n - 1) * 6;
        let nnn6 = NNN[col + 5];
        let nnn100 = nnn6 / 100;
        ip[ion - 1] = f64::from(nnn100) / r4(1000.0);
        let mut g = f64::from(nnn6 - nnn100 * 100);

        match n {
            1 => {
                // 1100: H I
                part[0] = 2.0;
                if t >= r4(9000.0) {
                    for i in 1..6 {
                        part[0] += GHYD[i] * exp_rn(-EHYD[i] * hckt);
                    }
                    let d1 = r4(109_677.576_f32 / 6.5_f32 / 6.5_f32) * hckt;
                    eval_d1_branch(
                        ion,
                        g,
                        d1,
                        potlo[ion - 1],
                        ip[ion - 1],
                        &mut part,
                        &mut tv,
                    );
                }
            }
            3 => {
                // 1110: He I
                part[0] = 1.0;
                if t >= r4(15_000.0) {
                    for i in 1..29 {
                        part[0] += GHE1[i] * exp_rn(-EHE1[i] * hckt);
                    }
                    let d1 = r4(109_677.576_f32 / 5.5_f32 / 5.5_f32) * hckt;
                    eval_d1_branch(
                        ion,
                        g,
                        d1,
                        potlo[ion - 1],
                        ip[ion - 1],
                        &mut part,
                        &mut tv,
                    );
                }
            }
            4 => {
                // 1120: He II
                part[1] = 2.0;
                if t >= r4(30_000.0) {
                    for i in 1..6 {
                        part[1] += GHE2[i] * exp_rn(-EHE2[i] * hckt);
                    }
                    let d1 = r4(4.0_f32 * 109_722.267_f32 / 6.5_f32 / 6.5_f32)
                        * hckt;
                    eval_d1_branch(
                        ion,
                        g,
                        d1,
                        potlo[ion - 1],
                        ip[ion - 1],
                        &mut part,
                        &mut tv,
                    );
                }
            }
            354 => {
                // 1130: C I
                let mut acc = 1.0
                    + 3.0 * exp_rn(-r4(16.42) * hckt)
                    + 5.0 * exp_rn(-r4(43.42) * hckt);
                for i in 1..14 {
                    acc += GC1[i] * exp_rn(-EC1[i] * hckt);
                }
                acc += 108.0 * exp_rn(-r4(80_000.0) * hckt)
                    + 189.0 * exp_rn(-r4(84_000.0) * hckt)
                    + 247.0 * exp_rn(-r4(87_000.0) * hckt)
                    + 231.0 * exp_rn(-r4(88_000.0) * hckt)
                    + 190.0 * exp_rn(-r4(89_000.0) * hckt)
                    + 300.0 * exp_rn(-r4(90_000.0) * hckt);
                part[0] = acc;
            }
            51 => {
                // 1140: Mg I
                let mut acc = 1.0;
                for i in 1..11 {
                    acc += GMG1[i] * exp_rn(-EMG1[i] * hckt);
                }
                acc += 5.0 * exp_rn(-r4(53_134.0) * hckt)
                    + 15.0 * exp_rn(-r4(54_192.0) * hckt)
                    + 28.0 * exp_rn(-r4(54_676.0) * hckt)
                    + 9.0 * exp_rn(-r4(57_853.0) * hckt);
                part[0] = acc;
                g = 4.0;
                let d1 = r4(109_734.83_f32 / 4.5_f32 / 4.5_f32) * hckt;
                eval_d1_branch(
                    ion,
                    g,
                    d1,
                    potlo[ion - 1],
                    ip[ion - 1],
                    &mut part,
                    &mut tv,
                );
            }
            57 => {
                // 1150: Al I
                let mut acc = 2.0 + 4.0 * exp_rn(-r4(112.061) * hckt);
                for i in 1..9 {
                    acc += GAL1[i] * exp_rn(-EAL1[i] * hckt);
                }
                acc += 10.0 * exp_rn(-r4(42_235.0) * hckt)
                    + 14.0 * exp_rn(-r4(43_831.0) * hckt);
                part[0] = acc;
                g = 2.0;
                let d1 = r4(109_735.08_f32 / 5.5_f32 / 5.5_f32) * hckt;
                eval_d1_branch(
                    ion,
                    g,
                    d1,
                    potlo[ion - 1],
                    ip[ion - 1],
                    &mut part,
                    &mut tv,
                );
            }
            63 => {
                // 1160: Si I
                let mut acc = 1.0
                    + 3.0 * exp_rn(-r4(77.115) * hckt)
                    + 5.0 * exp_rn(-r4(223.157) * hckt);
                for i in 1..11 {
                    acc += GSI1[i] * exp_rn(-ESI1[i] * hckt);
                }
                acc += 76.0 * exp_rn(-r4(53_000.0) * hckt)
                    + 71.0 * exp_rn(-r4(57_000.0) * hckt)
                    + 191.0 * exp_rn(-r4(60_000.0) * hckt)
                    + 240.0 * exp_rn(-r4(62_000.0) * hckt)
                    + 251.0 * exp_rn(-r4(63_000.0) * hckt)
                    + 300.0 * exp_rn(-r4(65_000.0) * hckt);
                part[0] = acc;
            }
            355 => {
                // 1132: C II
                let mut acc = 2.0 + 4.0 * exp_rn(-r4(63.42) * hckt);
                for i in 1..6 {
                    acc += GC2[i] * exp_rn(-EC2[i] * hckt);
                }
                acc += 6.0 * exp_rn(-r4(131_731.80) * hckt)
                    + 4.0 * exp_rn(-r4(142_027.1) * hckt)
                    + 10.0 * exp_rn(-r4(145_550.13) * hckt)
                    + 10.0 * exp_rn(-r4(150_463.62) * hckt)
                    + 2.0 * exp_rn(-r4(157_234.07) * hckt)
                    + 6.0 * exp_rn(-r4(162_500.0) * hckt)
                    + 42.0 * exp_rn(-r4(168_000.0) * hckt)
                    + 56.0 * exp_rn(-r4(178_000.0) * hckt)
                    + 102.0 * exp_rn(-r4(183_000.0) * hckt)
                    + 400.0 * exp_rn(-r4(188_000.0) * hckt);
                part[1] = acc;
            }
            52 => {
                // 1142: Mg II
                let mut acc = 2.0;
                for i in 1..6 {
                    acc += GMG2[i] * exp_rn(-EMG2[i] * hckt);
                }
                acc += 10.0 * exp_rn(-r4(93_310.80) * hckt)
                    + 14.0 * exp_rn(-r4(93_799.70) * hckt)
                    + 6.0 * exp_rn(-r4(97_464.32) * hckt)
                    + 10.0 * exp_rn(-r4(103_419.82) * hckt)
                    + 14.0 * exp_rn(-r4(103_689.89) * hckt)
                    + 18.0 * exp_rn(-r4(103_705.66) * hckt);
                part[1] = acc;
                g = 2.0;
                let d1 =
                    r4(4.0_f32 * 109_734.83_f32 / 5.5_f32 / 5.5_f32) * hckt;
                eval_d1_branch(
                    ion,
                    g,
                    d1,
                    potlo[ion - 1],
                    ip[ion - 1],
                    &mut part,
                    &mut tv,
                );
            }
            64 => {
                // 1162: Si II
                let mut acc = 2.0 + 4.0 * exp_rn(-r4(287.32) * hckt);
                for i in 1..6 {
                    acc += GSI2[i] * exp_rn(-ESI2[i] * hckt);
                }
                acc += 6.0 * exp_rn(-r4(81_231.59) * hckt)
                    + 6.0 * exp_rn(-r4(83_937.08) * hckt)
                    + 10.0 * exp_rn(-r4(101_024.09) * hckt)
                    + 14.0 * exp_rn(-r4(103_556.35) * hckt)
                    + 10.0 * exp_rn(-r4(108_800.0) * hckt)
                    + 42.0 * exp_rn(-r4(115_000.0) * hckt)
                    + 6.0 * exp_rn(-r4(121_000.0) * hckt)
                    + 38.0 * exp_rn(-r4(125_000.0) * hckt)
                    + 34.0 * exp_rn(-r4(132_000.0) * hckt);
                part[1] = acc;
                g = 2.0;
                let d1 =
                    r4(4.0_f32 * 109_734.83_f32 / 4.5_f32 / 4.5_f32) * hckt;
                eval_d1_branch(
                    ion,
                    g,
                    d1,
                    potlo[ion - 1],
                    ip[ion - 1],
                    &mut part,
                    &mut tv,
                );
            }
            96 => {
                // 1170: Ca I
                let mut acc = 1.0;
                for i in 1..8 {
                    acc += GCA1[i] * exp_rn(-ECA1[i] * hckt);
                }
                acc += 28.0 * exp_rn(-r4(37_000.0) * hckt)
                    + 67.0 * exp_rn(-r4(40_000.0) * hckt)
                    + 21.0 * exp_rn(-r4(43_000.0) * hckt)
                    + 34.0 * exp_rn(-r4(48_000.0) * hckt);
                part[0] = acc;
                g = 4.0;
                let d1 = r4(109_734.82_f32 / 4.5_f32 / 4.5_f32) * hckt;
                eval_d1_branch(
                    ion,
                    g,
                    d1,
                    potlo[ion - 1],
                    ip[ion - 1],
                    &mut part,
                    &mut tv,
                );
            }
            97 => {
                // 1172: Ca II
                let mut acc = 2.0;
                for i in 1..5 {
                    acc += GCA2[i] * exp_rn(-ECA2[i] * hckt);
                }
                acc += 12.0 * exp_rn(-r4(68_000.0) * hckt);
                part[1] = acc;
                g = 2.0;
                let d1 = r4(109_734.83_f32 / 4.5_f32 / 4.5_f32) * hckt;
                eval_d1_branch(
                    ion,
                    g,
                    d1,
                    potlo[ion - 1],
                    ip[ion - 1],
                    &mut part,
                    &mut tv,
                );
            }
            27 => {
                // 1180: O I
                let mut acc = 5.0
                    + 3.0 * exp_rn(-r4(158.265) * hckt)
                    + exp_rn(-r4(226.977) * hckt);
                for i in 1..13 {
                    acc += GO1[i] * exp_rn(-EO1[i] * hckt);
                }
                acc += 15.0 * exp_rn(-r4(101_140.0) * hckt)
                    + 131.0 * exp_rn(-r4(103_000.0) * hckt)
                    + 128.0 * exp_rn(-r4(105_000.0) * hckt)
                    + 600.0 * exp_rn(-r4(107_000.0) * hckt);
                part[0] = acc;
            }
            45 => {
                // 1190: Na I
                let mut acc = 2.0;
                for i in 1..8 {
                    acc += GNA1[i] * exp_rn(-ENA1[i] * hckt);
                }
                acc += 10.0 * exp_rn(-r4(34_548.745) * hckt)
                    + 14.0 * exp_rn(-r4(34_586.96) * hckt);
                part[0] = acc;
                g = 2.0;
                let d1 = r4(109_734.83_f32 / 4.5_f32 / 4.5_f32) * hckt;
                eval_d1_branch(
                    ion,
                    g,
                    d1,
                    potlo[ion - 1],
                    ip[ion - 1],
                    &mut part,
                    &mut tv,
                );
            }
            14 => {
                // 1200: B I
                let mut acc = 2.0 + 4.0 * exp_rn(-r4(15.25) * hckt);
                for i in 1..7 {
                    acc += GB1[i] * exp_rn(-EB1[i] * hckt);
                }
                acc += 6.0 * exp_rn(-r4(57_786.80) * hckt)
                    + 10.0 * exp_rn(-r4(59_989.0) * hckt)
                    + 14.0 * exp_rn(-r4(60_031.03) * hckt)
                    + 2.0 * exp_rn(-r4(63_561.0) * hckt);
                part[0] = acc;
                g = 2.0;
                let d1 = r4(109_734.83_f32 / 4.5_f32 / 4.5_f32) * hckt;
                eval_d1_branch(
                    ion,
                    g,
                    d1,
                    potlo[ion - 1],
                    ip[ion - 1],
                    &mut part,
                    &mut tv,
                );
            }
            91 => {
                // 1210: K I
                let mut acc = 2.0;
                for i in 1..8 {
                    acc += GK1[i] * exp_rn(-EK1[i] * hckt);
                }
                acc += 10.0 * exp_rn(-r4(27_397.077) * hckt)
                    + 14.0 * exp_rn(-r4(28_127.85) * hckt);
                part[0] = acc;
                g = 2.0;
                let d1 = r4(109_734.83_f32 / 5.5_f32 / 5.5_f32) * hckt;
                eval_d1_branch(
                    ion,
                    g,
                    d1,
                    potlo[ion - 1],
                    ip[ion - 1],
                    &mut part,
                    &mut tv,
                );
            }
            _ => {
                let t2000 = ip[ion - 1] * 2000.0 / 11.0;
                #[allow(clippy::cast_possible_truncation)]
                let it = (t / t2000 - 0.5).trunc() as i32;
                let it = it.clamp(1, 9);
                let dt = t / t2000 - f64::from(it) - 0.5;
                let mut pmin = 1.0_f64;
                let i = ((it + 1) / 2) as usize;
                let entry = NNN[col + i - 1];
                let k1 = entry / 100_000;
                let k2 = entry - k1 * 100_000;
                let k3 = k2 / 10;
                let mut kscale = (k2 - k3 * 10) as usize;
                let (p1, p2) = if it % 2 == 0 {
                    let p1 = f64::from(k3) * SCALE[kscale - 1];
                    let next = NNN[col + i];
                    let k1n = next / 100_000;
                    kscale = (next % 10) as usize;
                    let p2 = f64::from(k1n) * SCALE[kscale - 1];
                    (p1, p2)
                } else {
                    let p1 = f64::from(k1) * SCALE[kscale - 1];
                    let p2 = f64::from(k3) * SCALE[kscale - 1];
                    if dt < 0.0 && kscale <= 1 {
                        #[allow(clippy::cast_possible_truncation)]
                        let kp1 = p1.trunc() as i32;
                        #[allow(clippy::cast_possible_truncation)]
                        let kp2 = (p2 + 0.5).trunc() as i32;
                        if kp1 == kp2 {
                            pmin = f64::from(kp1);
                        }
                    }
                    (p1, p2)
                };
                part[ion - 1] = pmin.max(p1 + (p2 - p1) * dt);
                if g != 0.0 && potlo[ion - 1] >= r4(0.1) && t >= t2000 * 4.0 {
                    if t > t2000 * 11.0 {
                        tv = (t2000 * 11.0) * r4(8.6171e-5);
                    }
                    let d1 = r4(0.1) / tv;
                    eval_d1_branch(
                        ion,
                        g,
                        d1,
                        potlo[ion - 1],
                        ip[ion - 1],
                        &mut part,
                        &mut tv,
                    );
                }
            }
        }
    }

    if mode1 != 3 {
        let cf = 2.0 * CF_CONST * t * t.sqrt() / xne;
        for ion in 2..=nion2 {
            let arg = ((ip[ion - 2] - potlo[ion - 2]) / tv).min(75.0);
            f[ion - 1] = cf * part[ion - 1] / part[ion - 2] * exp_rn(-arg);
        }
        f[0] = 1.0;
        let mut l = nion2 + 1;
        for _ in 2..=nion2 {
            l -= 1;
            f[0] = 1.0 + f[l - 1] * f[0];
        }
        f[0] = 1.0 / f[0];
        for ion in 2..=nion2 {
            f[ion - 1] *= f[ion - 2];
        }
    }

    if mode < 10 {
        match mode1 {
            1 => answer[0] = f[nion as usize - 1] / part[nion as usize - 1],
            2 => answer[0] = f[nion as usize - 1],
            3 => answer[0] = part[nion as usize - 1],
            4 => {
                let mut sum = 0.0;
                for (ion, &fi) in f[1..nion2].iter().enumerate() {
                    sum += fi
                        * f64::from(i32::try_from(ion + 1).expect("ion fits"));
                }
                answer[0] = sum;
            }
            _ => {}
        }
    } else {
        match mode1 {
            1 => {
                for (dst, (&fi, &pi)) in answer[..nion as usize]
                    .iter_mut()
                    .zip(f[..nion as usize].iter().zip(&part[..nion as usize]))
                {
                    *dst = fi / pi;
                }
            }
            2 => {
                answer[..nion as usize].copy_from_slice(&f[..nion as usize]);
            }
            3 => {
                answer[..nion as usize].copy_from_slice(&part[..nion as usize]);
            }
            4 => {
                let mut sum = 0.0;
                for (ion, &fi) in f[1..nion2].iter().enumerate() {
                    sum += fi
                        * f64::from(i32::try_from(ion + 1).expect("ion fits"));
                }
                answer[0] = sum;
            }
            _ => {}
        }
    }
}
